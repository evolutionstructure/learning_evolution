# evaluate_blinded_fitness.py


from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from tokenizer import NucleotideTokenizer, TokenizerConfig
from predict_future_generations import (
    FitnessPredictionModel,
    load_checkpoint_payload,
    infer_model_config_from_checkpoint,
    get_target_normalization,
    get_calibration_summary,
    z_from_interval_level,
)
from fitness_dataset import (
    EvolutionFeatureConfig,
    _single_sequence_evolution_features,
    _truncate_evolution,
    _validate_evolution,
    infer_extra_feature_dim,
)
from fitness_metrics import (
    regression_metrics,
    calibration_metrics,
    gaussian_nll_metrics,
)


# IO


def open_text(path: str):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)



# Helpers

def is_known_fitness(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, str) and not x.strip():
        return False
    try:
        y = float(x)
    except Exception:
        return False
    return math.isfinite(y)


def as_float_or_none(x: Any) -> float | None:
    if not is_known_fitness(x):
        return None
    return float(x)


def _normalize_seq(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().upper()
    if s.lower() == "nan":
        return ""
    return "".join(s.split())


def _pad_feature_vector(feats: list[float], target_dim: int) -> torch.Tensor:
    if len(feats) > target_dim:
        raise ValueError(f"Feature vector larger than target_dim: {len(feats)} > {target_dim}")
    if len(feats) < target_dim:
        feats = feats + [0.0] * (target_dim - len(feats))
    return torch.tensor(feats, dtype=torch.float32)


def variance_interval(
    mean: float,
    variance: float | None,
    *,
    z_value: float,
) -> tuple[float | None, float | None, float | None]:
    if variance is None or variance < 0 or not math.isfinite(variance):
        return None, None, None
    std = math.sqrt(max(variance, 0.0))
    lower = mean - z_value * std
    upper = mean + z_value * std
    return std, lower, upper


def conformal_interval(
    mean: float,
    calibration_summary: dict[str, Any] | None,
    *,
    level: float,
) -> tuple[float | None, float | None, float | None]:
    if calibration_summary is None:
        return None, None, None

    quantiles = calibration_summary.get("quantiles", {})
    if not isinstance(quantiles, dict) or not quantiles:
        return None, None, None

    key = str(level)
    if key in quantiles:
        radius = float(quantiles[key])
    else:
        try:
            available = sorted((float(k), float(v)) for k, v in quantiles.items())
        except Exception:
            return None, None, None
        if not available:
            return None, None, None
        _, radius = min(available, key=lambda kv: abs(kv[0] - level))

    lower = mean - radius
    upper = mean + radius
    return radius, lower, upper


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


# Dataset

class BlindedFitnessEvalDataset(Dataset):
    """
    Reads rows containing:
      - sequence (required)
      - fitness  (optional, but usually present for blinded evaluation)
      - generation, family, id (optional)
      - evolution (optional)

    The model will only use sequence/input_ids (+ engineered extra_features if enabled).
    The true fitness is carried alongside as actual_fitness for evaluation/export.
    """

    def __init__(
        self,
        path: str,
        tokenizer: NucleotideTokenizer,
        *,
        evolution_config: EvolutionFeatureConfig,
        extra_feature_dim: int,
        use_extra_features: bool,
        min_length: int = 1,
        max_length: int | None = None,
        min_generation: int | None = None,
        max_generation: int | None = None,
        require_actual_fitness: bool = False,
    ):
        self.rows: list[dict[str, Any]] = []
        self.evolution_config = evolution_config
        self.extra_feature_dim = int(extra_feature_dim)
        self.use_extra_features = bool(use_extra_features)

        with open_text(path) as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                obj = json.loads(line)

                seq = _normalize_seq(obj.get("sequence", ""))
                if not seq:
                    continue

                if max_length is not None:
                    seq = seq[:max_length]

                if len(seq) < min_length:
                    continue

                generation = obj.get("generation", -1)
                try:
                    generation = int(generation)
                except Exception:
                    generation = -1

                if min_generation is not None and generation < min_generation:
                    continue
                if max_generation is not None and generation > max_generation:
                    continue

                actual_fitness = as_float_or_none(obj.get("fitness"))
                if require_actual_fitness and actual_fitness is None:
                    continue

                evo = obj.get("evolution")
                if max_length is not None and evo is not None:
                    evo = _truncate_evolution(evo, max_length)
                evo = _validate_evolution(seq, evo, field_name="evolution") if evo is not None else None

                row: dict[str, Any] = {
                    "id": str(obj.get("id", f"row_{i}")),
                    "generation": generation,
                    "family": str(obj.get("family", "unknown")),
                    "domain": str(obj.get("domain", "unknown")),
                    "source": str(obj.get("source", "unknown")),
                    "sequence": seq,
                    "actual_fitness": actual_fitness,
                    "raw_row": obj,
                    "input_ids": tokenizer.encode_to_tensor(seq),
                }

                if self.use_extra_features:
                    extra = _single_sequence_evolution_features(seq, evo, evolution_config)
                    row["extra_features"] = _pad_feature_vector(extra, self.extra_feature_dim)

                self.rows.append(row)

        if not self.rows:
            raise ValueError(f"No valid rows loaded from {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_eval(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    if not batch:
        raise ValueError("Received empty batch.")

    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids = []
    attention_mask = []

    ids = []
    seqs = []
    gens = []
    fams = []
    domains = []
    sources = []
    actuals = []
    raw_rows = []

    has_extra = any("extra_features" in x for x in batch)
    extra_features = []

    for x in batch:
        ids_t = x["input_ids"]
        L = len(ids_t)
        pad = max_len - L

        input_ids.append(
            torch.cat(
                [
                    ids_t,
                    torch.full((pad,), pad_token_id, dtype=ids_t.dtype),
                ]
            )
        )
        attention_mask.append(
            torch.cat(
                [
                    torch.ones(L, dtype=torch.bool),
                    torch.zeros(pad, dtype=torch.bool),
                ]
            )
        )

        ids.append(x["id"])
        seqs.append(x["sequence"])
        gens.append(x["generation"])
        fams.append(x["family"])
        domains.append(x["domain"])
        sources.append(x["source"])
        actuals.append(x["actual_fitness"])
        raw_rows.append(x["raw_row"])

        if has_extra:
            if "extra_features" not in x:
                raise KeyError(
                    "Inconsistent batch: some samples have extra_features and some do not."
                )
            extra_features.append(x["extra_features"].float())

    out = {
        "input_ids": torch.stack(input_ids).long(),
        "attention_mask": torch.stack(attention_mask).bool(),
        "id": ids,
        "sequence": seqs,
        "generation": gens,
        "family": fams,
        "domain": domains,
        "source": sources,
        "actual_fitness": actuals,
        "raw_row": raw_rows,
    }

    if has_extra:
        out["extra_features"] = torch.stack(extra_features).float()

    return out


# Args

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_jsonl", required=True)

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--max_length", type=int, default=None)

    p.add_argument("--min_generation", type=int, default=None)
    p.add_argument("--max_generation", type=int, default=None)
    p.add_argument(
        "--require_actual_fitness",
        action="store_true",
        help="Keep only rows with known true fitness. Recommended for blinded evaluation.",
    )

    p.add_argument(
        "--interval_level",
        type=float,
        default=0.95,
        help="Prediction interval level, e.g. 0.95.",
    )
    p.add_argument(
        "--use_variance_interval",
        action="store_true",
        help="Emit intervals from predicted variance when available.",
    )
    p.add_argument(
        "--use_calibrated_interval",
        action="store_true",
        help="Emit conformal/calibrated intervals using calibration_summary.",
    )
    p.add_argument(
        "--calibration_summary_json",
        default=None,
        help="Optional external calibration summary JSON. If omitted, tries checkpoint payload.",
    )

    p.add_argument(
        "--merge_raw_row",
        action="store_true",
        help="Start output rows from original input rows and append evaluation columns.",
    )
    p.add_argument(
        "--metrics_json",
        default=None,
        help="Optional path to write aggregate metrics JSON.",
    )

    # Optional explicit overrides. By default, inferred from checkpoint.
    p.add_argument("--token_dim", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=None)
    p.add_argument("--num_layers", type=int, default=None)
    p.add_argument("--cnn_hidden_dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--num_global_tokens", type=int, default=None)

    return p.parse_args()



# Main


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = load_checkpoint_payload(args.checkpoint, device=device)
    inferred = infer_model_config_from_checkpoint(ckpt)

    # allow CLI overrides for core dims only
    model_cfg = dict(inferred)
    for key in [
        "token_dim",
        "hidden_dim",
        "num_heads",
        "num_layers",
        "cnn_hidden_dim",
        "dropout",
        "num_global_tokens",
    ]:
        val = getattr(args, key)
        if val is not None:
            model_cfg[key] = val

    evo_cfg = EvolutionFeatureConfig(
        constrained_threshold=float(model_cfg["constrained_threshold"]),
        include_presence_flags=bool(model_cfg["include_presence_flags"]),
    )

    inferred_extra_dim = infer_extra_feature_dim(evo_cfg)
    ckpt_extra_dim = int(model_cfg["extra_feature_dim"])
    if ckpt_extra_dim <= 0:
        ckpt_extra_dim = inferred_extra_dim
        model_cfg["extra_feature_dim"] = ckpt_extra_dim

    tokenizer = NucleotideTokenizer(
        TokenizerConfig(
            add_bos=True,
            add_eos=True,
            map_t_to_u=True,
            allow_ambiguous_iupac=True,
        )
    )

    ds = BlindedFitnessEvalDataset(
        path=args.input_jsonl,
        tokenizer=tokenizer,
        evolution_config=evo_cfg,
        extra_feature_dim=ckpt_extra_dim,
        use_extra_features=bool(model_cfg["use_extra_features"]),
        min_length=args.min_length,
        max_length=args.max_length,
        min_generation=args.min_generation,
        max_generation=args.max_generation,
        require_actual_fitness=args.require_actual_fitness,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate_eval(b, tokenizer.pad_token_id),
    )

    model = FitnessPredictionModel(
        tokenizer=tokenizer,
        token_dim=int(model_cfg["token_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_heads=int(model_cfg["num_heads"]),
        num_layers=int(model_cfg["num_layers"]),
        cnn_hidden_dim=int(model_cfg["cnn_hidden_dim"]),
        dropout=float(model_cfg["dropout"]),
        num_global_tokens=int(model_cfg["num_global_tokens"]),
        predict_uncertainty=bool(model_cfg["predict_uncertainty"]),
        extra_feature_dim=int(model_cfg["extra_feature_dim"]),
        use_extra_features=bool(model_cfg["use_extra_features"]),
        extra_feature_hidden_dim=int(model_cfg["extra_feature_hidden_dim"]),
        use_gated_fusion=bool(model_cfg["use_gated_fusion"]),
    ).to(device)

    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"[WARN] Unexpected checkpoint keys (first 10): {unexpected[:10]}")
    if missing:
        print(f"[WARN] Missing checkpoint keys (first 10): {missing[:10]}")

    target_mean, target_std = get_target_normalization(ckpt)
    calibration_summary = get_calibration_summary(ckpt, args.calibration_summary_json)

    model.eval()

    z_value = z_from_interval_level(args.interval_level)
    level_pct = int(round(args.interval_level * 100))

    output_rows: list[dict[str, Any]] = []

    all_pred: list[float] = []
    all_true: list[float] = []
    all_var: list[float] = []
    all_log_var: list[float] = []

    n_with_actual = 0
    n_with_variance = 0
    n_cov_var_den = 0
    n_cov_var_num = 0
    n_cov_cal_den = 0
    n_cov_cal_num = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)

        pred_t = outputs["prediction"]
        pred_t = pred_t * target_std + target_mean
        pred_list = pred_t.reshape(-1).detach().cpu().tolist()

        if "log_variance" in outputs and outputs["log_variance"] is not None:
            log_var_t = outputs["log_variance"]
            if target_std > 0:
                log_var_t = log_var_t + (2.0 * math.log(target_std))
            var_list = torch.exp(log_var_t).reshape(-1).detach().cpu().tolist()
            logvar_list = log_var_t.reshape(-1).detach().cpu().tolist()
        else:
            var_list = [None] * len(pred_list)
            logvar_list = [None] * len(pred_list)

        for i, mean_pred in enumerate(pred_list):
            raw_row = batch["raw_row"][i]
            if args.merge_raw_row:
                row = dict(raw_row)
            else:
                row = {
                    "id": batch["id"][i],
                    "generation": batch["generation"][i],
                    "family": batch["family"][i],
                    "domain": batch["domain"][i],
                    "source": batch["source"][i],
                    "sequence": batch["sequence"][i],
                }

            actual = batch["actual_fitness"][i]
            variance = var_list[i]
            log_variance = logvar_list[i]

            row["predicted_fitness"] = float(mean_pred)
            row["actual_fitness"] = None if actual is None else float(actual)

            if actual is not None:
                err = float(mean_pred) - float(actual)
                row["error"] = err
                row["abs_error"] = abs(err)
                row["squared_error"] = err * err
                all_pred.append(float(mean_pred))
                all_true.append(float(actual))
                n_with_actual += 1
            else:
                row["error"] = None
                row["abs_error"] = None
                row["squared_error"] = None

            if variance is not None:
                row["predicted_variance"] = float(variance)
                row["predicted_log_variance"] = float(log_variance)
                n_with_variance += 1
                if actual is not None:
                    all_var.append(float(variance))
                    all_log_var.append(float(log_variance))
            else:
                row["predicted_variance"] = None
                row["predicted_log_variance"] = None

            # Variance interval
            if args.use_variance_interval:
                std, lower, upper = variance_interval(
                    float(mean_pred),
                    float(variance) if variance is not None else None,
                    z_value=z_value,
                )
                row["predicted_std"] = None if std is None else float(std)
                row[f"variance_pi_lower_{level_pct}"] = None if lower is None else float(lower)
                row[f"variance_pi_upper_{level_pct}"] = None if upper is None else float(upper)

                if actual is not None and lower is not None and upper is not None:
                    covered = float(lower <= float(actual) <= upper)
                    row["covered_variance_pi"] = covered
                    n_cov_var_den += 1
                    n_cov_var_num += int(covered)
                else:
                    row["covered_variance_pi"] = None
            else:
                row["predicted_std"] = None
                row[f"variance_pi_lower_{level_pct}"] = None
                row[f"variance_pi_upper_{level_pct}"] = None
                row["covered_variance_pi"] = None

            # Calibrated interval
            if args.use_calibrated_interval:
                radius, lower, upper = conformal_interval(
                    float(mean_pred),
                    calibration_summary,
                    level=args.interval_level,
                )
                row["calibrated_radius"] = None if radius is None else float(radius)
                row[f"calibrated_pi_lower_{level_pct}"] = None if lower is None else float(lower)
                row[f"calibrated_pi_upper_{level_pct}"] = None if upper is None else float(upper)

                if actual is not None and lower is not None and upper is not None:
                    covered = float(lower <= float(actual) <= upper)
                    row["covered_calibrated_pi"] = covered
                    n_cov_cal_den += 1
                    n_cov_cal_num += int(covered)
                else:
                    row["covered_calibrated_pi"] = None
            else:
                row["calibrated_radius"] = None
                row[f"calibrated_pi_lower_{level_pct}"] = None
                row[f"calibrated_pi_upper_{level_pct}"] = None
                row["covered_calibrated_pi"] = None

            output_rows.append(row)

    save_jsonl(args.output_jsonl, output_rows)
    print(f"[DONE] wrote {len(output_rows)} rows to {args.output_jsonl}")

    if args.metrics_json is not None:
        metrics: dict[str, Any] = {
            "n_rows": len(output_rows),
            "n_with_actual_fitness": n_with_actual,
            "n_with_predicted_variance": n_with_variance,
            "interval_level": float(args.interval_level),
            "used_variance_interval": bool(args.use_variance_interval),
            "used_calibrated_interval": bool(args.use_calibrated_interval),
            "extra_feature_dim": int(model_cfg["extra_feature_dim"]),
            "use_extra_features": bool(model_cfg["use_extra_features"]),
        }

        if all_true:
            metrics.update(regression_metrics(all_pred, all_true))

        if all_var and len(all_var) == len(all_true) and len(all_log_var) == len(all_true):
            metrics.update(calibration_metrics(all_pred, all_var, all_true))
            metrics.update(gaussian_nll_metrics(all_pred, all_log_var, all_true))

        if args.use_variance_interval and n_cov_var_den > 0:
            metrics[f"variance_pi_coverage_{level_pct}"] = float(n_cov_var_num / n_cov_var_den)
            metrics[f"variance_pi_coverage_count_{level_pct}"] = int(n_cov_var_den)

        if args.use_calibrated_interval and n_cov_cal_den > 0:
            metrics[f"calibrated_pi_coverage_{level_pct}"] = float(n_cov_cal_num / n_cov_cal_den)
            metrics[f"calibrated_pi_coverage_count_{level_pct}"] = int(n_cov_cal_den)

        save_json(args.metrics_json, metrics)
        print(f"[DONE] wrote metrics to {args.metrics_json}")


if __name__ == "__main__":
    main()