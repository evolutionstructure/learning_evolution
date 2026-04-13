# Evaluate  Train Fitness

from __future__ import annotations

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from tokenizer import NucleotideTokenizer, TokenizerConfig
from fitness_metrics import regression_metrics
from train_fitness import FitnessPredictionModel


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}") from e
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object in {path} at line {line_num}, got {type(obj).__name__}"
                )
            rows.append(obj)
    return rows


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_sequence(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().upper()
    if s.lower() == "nan":
        return ""
    return "".join(s.split())


def as_float_or_none(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, str) and not x.strip():
        return None
    try:
        y = float(x)
    except Exception:
        return None
    if not math.isfinite(y):
        return None
    return float(y)


def infer_row_id(row: dict[str, Any], idx: int) -> str:
    rid = row.get("id", None)
    if rid is not None and str(rid).strip():
        return str(rid)
    seq = normalize_sequence(row.get("sequence", ""))
    if seq:
        return f"row_{idx}_{seq[:24]}"
    return f"row_{idx}"


class FutureFitnessDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer: NucleotideTokenizer,
        *,
        min_length: int = 1,
        max_length: int | None = None,
        require_actual_fitness: bool = False,
        min_generation: int | None = None,
        max_generation: int | None = None,
    ):
        rows = load_jsonl(path)
        cleaned: list[dict[str, Any]] = []

        for idx, row in enumerate(rows):
            seq = normalize_sequence(row.get("sequence", ""))
            if not seq:
                continue

            if max_length is not None:
                seq = seq[:max_length]
            if len(seq) < min_length:
                continue

            generation_raw = row.get("generation", -1)
            try:
                generation = int(generation_raw)
            except Exception:
                generation = -1

            if min_generation is not None and generation < min_generation:
                continue
            if max_generation is not None and generation > max_generation:
                continue

            actual = as_float_or_none(row.get("fitness"))

            if require_actual_fitness and actual is None:
                continue

            cleaned.append(
                {
                    "id": infer_row_id(row, idx),
                    "sequence": seq,
                    "generation": generation,
                    "actual_fitness": actual,
                    "raw_row": row,
                    "input_ids": tokenizer.encode_to_tensor(seq),
                }
            )

        if not cleaned:
            raise ValueError(f"No valid rows loaded from {path}")

        self.rows = cleaned

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    if not batch:
        raise ValueError("Received empty batch.")

    max_len = max(int(x["input_ids"].numel()) for x in batch)

    input_ids = []
    attention_mask = []

    ids = []
    seqs = []
    gens = []
    actuals = []
    raw_rows = []

    for x in batch:
        ids_t = x["input_ids"]
        L = int(ids_t.numel())
        pad = max_len - L

        input_ids.append(
            torch.cat(
                [ids_t, torch.full((pad,), pad_token_id, dtype=ids_t.dtype)],
                dim=0,
            )
        )
        attention_mask.append(
            torch.cat(
                [torch.ones(L, dtype=torch.bool), torch.zeros(pad, dtype=torch.bool)],
                dim=0,
            )
        )

        ids.append(x["id"])
        seqs.append(x["sequence"])
        gens.append(x["generation"])
        actuals.append(x["actual_fitness"])
        raw_rows.append(x["raw_row"])

    return {
        "input_ids": torch.stack(input_ids).long(),
        "attention_mask": torch.stack(attention_mask).bool(),
        "id": ids,
        "sequence": seqs,
        "generation": gens,
        "actual_fitness": actuals,
        "raw_row": raw_rows,
    }


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    merge_raw_row: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()

    output_rows: list[dict[str, Any]] = []
    all_pred: list[float] = []
    all_true: list[float] = []

    by_gen_pred: dict[int, list[float]] = {}
    by_gen_true: dict[int, list[float]] = {}

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        pred = outputs["prediction"].detach().cpu().reshape(-1).tolist()

        for i, p in enumerate(pred):
            row = dict(batch["raw_row"][i]) if merge_raw_row else {}

            actual = batch["actual_fitness"][i]
            gen = int(batch["generation"][i])

            row["id"] = batch["id"][i]
            row["sequence"] = batch["sequence"][i]
            row["generation"] = gen
            row["predicted_fitness"] = float(p)
            row["actual_fitness"] = None if actual is None else float(actual)

            if actual is not None:
                err = float(p) - float(actual)
                row["error"] = err
                row["abs_error"] = abs(err)
                row["squared_error"] = err * err

                all_pred.append(float(p))
                all_true.append(float(actual))

                by_gen_pred.setdefault(gen, []).append(float(p))
                by_gen_true.setdefault(gen, []).append(float(actual))
            else:
                row["error"] = None
                row["abs_error"] = None
                row["squared_error"] = None

            output_rows.append(row)

    metrics: dict[str, Any] = {
        "n_rows": len(output_rows),
        "n_with_actual_fitness": len(all_true),
    }

    if all_true:
        metrics.update(regression_metrics(all_pred, all_true))

    metrics_by_generation: dict[str, dict[str, Any]] = {}
    for gen in sorted(by_gen_pred):
        metrics_by_generation[str(gen)] = regression_metrics(
            by_gen_pred[gen],
            by_gen_true[gen],
        )

    metrics["metrics_by_generation"] = metrics_by_generation

    return output_rows, metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--metrics_json", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--min_generation", type=int, default=None)
    p.add_argument("--max_generation", type=int, default=None)
    p.add_argument("--require_actual_fitness", action="store_true")
    p.add_argument("--merge_raw_row", action="store_true")
    p.add_argument(
        "--head_type",
        default="transformer",
        choices=["transformer", "cnn", "fused"],
    )
    args = p.parse_args()

    device = torch.device(args.device)
    tokenizer = NucleotideTokenizer(TokenizerConfig())

    dataset = FutureFitnessDataset(
        args.input_jsonl,
        tokenizer,
        min_length=args.min_length,
        max_length=args.max_length,
        require_actual_fitness=args.require_actual_fitness,
        min_generation=args.min_generation,
        max_generation=args.max_generation,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )

    model = FitnessPredictionModel(
        tokenizer,
        head_type=args.head_type,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print(f"[WARN] Missing checkpoint keys (first 10): {missing[:10]}")
    if unexpected:
        print(f"[WARN] Unexpected checkpoint keys (first 10): {unexpected[:10]}")

    rows, metrics = run_inference(
        model,
        loader,
        device,
        merge_raw_row=args.merge_raw_row,
    )

    save_jsonl(args.output_jsonl, rows)
    save_json(args.metrics_json, metrics)

    print(f"[DONE] wrote predictions to {args.output_jsonl}")
    print(f"[DONE] wrote metrics to {args.metrics_json}")


if __name__ == "__main__":
    main()
