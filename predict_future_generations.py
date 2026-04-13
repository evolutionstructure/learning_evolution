# predict_future_generations.py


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
from model import GenomicModel, GenomicModelConfig
from embeddings import EmbeddingConfig
from cnn import CNNConfig
from transformer_encoder import TransformerConfig
from fitness_head import FitnessHead, FitnessHeadConfig
from fitness_dataset import (
    EvolutionFeatureConfig,
    _single_sequence_evolution_features,
    _truncate_evolution,
    _validate_evolution,
    infer_extra_feature_dim,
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



# DATA HELPERS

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


# DATASET

class FutureGenerationDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer: NucleotideTokenizer,
        *,
        evolution_config: EvolutionFeatureConfig,
        extra_feature_dim: int,
        min_length: int = 1,
        max_length: int | None = None,
        require_missing_fitness: bool = False,
        min_generation: int | None = None,
    ):
        self.rows: list[dict[str, Any]] = []
        self.evolution_config = evolution_config
        self.extra_feature_dim = int(extra_feature_dim)

        with open_text(path) as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                obj = json.loads(line)

                seq = _normalize_seq(obj.get("sequence", ""))
                if len(seq) < min_length:
                    continue

                if max_length is not None:
                    seq = seq[:max_length]

                if not seq:
                    continue

                generation = int(obj.get("generation", -1))

                if min_generation is not None and generation < min_generation:
                    continue

                if require_missing_fitness:
                    fitness = obj.get("fitness", None)
                    has_fitness = False
                    if fitness is not None:
                        if not (isinstance(fitness, str) and not fitness.strip()):
                            try:
                                x = float(fitness)
                                has_fitness = (x == x)
                            except Exception:
                                has_fitness = False
                    if has_fitness:
                        continue

                evo = obj.get("evolution")
                if max_length is not None and evo is not None:
                    evo = _truncate_evolution(evo, max_length)

                evo = _validate_evolution(seq, evo, field_name="evolution") if evo is not None else None
                extra = _single_sequence_evolution_features(seq, evo, evolution_config)

                self.rows.append(
                    {
                        "id": str(obj.get("id", f"row_{i}")),
                        "generation": generation,
                        "family": str(obj.get("family", "unknown")),
                        "domain": str(obj.get("domain", "unknown")),
                        "source": str(obj.get("source", "unknown")),
                        "sequence": seq,
                        "raw_row": obj,
                        "input_ids": tokenizer.encode_to_tensor(seq),
                        "extra_features": _pad_feature_vector(extra, self.extra_feature_dim),
                    }
                )

        if not self.rows:
            raise ValueError(f"No valid rows loaded from {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def collate(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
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
    raw_rows = []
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
        raw_rows.append(x["raw_row"])
        extra_features.append(x["extra_features"].float())

    return {
        "input_ids": torch.stack(input_ids).long(),
        "attention_mask": torch.stack(attention_mask).bool(),
        "extra_features": torch.stack(extra_features).float(),
        "id": ids,
        "sequence": seqs,
        "generation": gens,
        "family": fams,
        "domain": domains,
        "source": sources,
        "raw_row": raw_rows,
    }

# MODEL

class FitnessPredictionModel(torch.nn.Module):
    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        *,
        token_dim: int = 256,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        cnn_hidden_dim: int = 256,
        dropout: float = 0.2,
        num_global_tokens: int = 2,
        predict_uncertainty: bool = True,
        extra_feature_dim: int = 0,
        use_extra_features: bool = True,
        extra_feature_hidden_dim: int = 256,
        use_gated_fusion: bool = True,
    ):
        super().__init__()

        self.predict_uncertainty = predict_uncertainty
        self.extra_feature_dim = int(extra_feature_dim)
        self.use_extra_features = bool(use_extra_features and self.extra_feature_dim > 0)

        self.encoder = GenomicModel(
            tokenizer=tokenizer,
            config=GenomicModelConfig(
                embedding=EmbeddingConfig(d_model=token_dim),
                cnn=CNNConfig(d_model=token_dim, hidden_dim=cnn_hidden_dim),
                transformer=TransformerConfig(
                    d_model=token_dim,
                    num_heads=num_heads,
                    num_layers=num_layers,
                ),
                num_global_tokens=num_global_tokens,
            ),
        )

        pooled_dim = token_dim * 2 if num_global_tokens > 0 else token_dim

        self.head = FitnessHead(
            FitnessHeadConfig(
                token_dim=token_dim,
                pooled_dim=pooled_dim,
                hidden_dim=hidden_dim,
                depth=2,
                dropout=dropout,
                predict_uncertainty=predict_uncertainty,
                use_attention_pooling=True,
                extra_feature_dim=self.extra_feature_dim,
                use_extra_features=self.use_extra_features,
                extra_feature_hidden_dim=extra_feature_hidden_dim,
                use_gated_fusion=use_gated_fusion,
            )
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        extra_features = batch.get("extra_features")
        if self.use_extra_features and extra_features is None:
            raise KeyError(
                "Batch is missing 'extra_features' but model was configured to use them."
            )

        enc = self.encoder(
            batch["input_ids"],
            batch["attention_mask"],
        )

        return self.head(
            pooled_output=enc["pooled_output"],
            last_hidden_state=enc["last_hidden_state"],
            attention_mask=batch["attention_mask"],
            extra_features=extra_features,
        )


# HELPERS


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def load_checkpoint_payload(path: str, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        return ckpt
    return {"model_state_dict": ckpt}


def infer_model_config_from_checkpoint(ckpt: dict[str, Any]) -> dict[str, Any]:
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    token_dim = int(cfg.get("token_dim", 256))
    hidden_dim = int(cfg.get("hidden_dim", 512))
    num_heads = int(cfg.get("num_heads", 8))
    num_layers = int(cfg.get("num_layers", 8))
    cnn_hidden_dim = int(cfg.get("cnn_hidden_dim", token_dim))
    dropout = float(cfg.get("dropout", 0.2))
    num_global_tokens = int(cfg.get("num_global_tokens", 2))
    loss_type = str(cfg.get("loss_type", "gaussian_nll"))

    predict_uncertainty = (loss_type == "gaussian_nll")

    extra_feature_dim = int(cfg.get("extra_feature_dim", 0))
    use_extra_features = bool(cfg.get("use_extra_features", extra_feature_dim > 0))
    extra_feature_hidden_dim = int(cfg.get("extra_feature_hidden_dim", 256))
    use_gated_fusion = bool(cfg.get("use_gated_fusion", True))

    constrained_threshold = float(cfg.get("constrained_threshold", 0.80))
    include_presence_flags = bool(cfg.get("include_presence_flags", True))

    return {
        "token_dim": token_dim,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "cnn_hidden_dim": cnn_hidden_dim,
        "dropout": dropout,
        "num_global_tokens": num_global_tokens,
        "predict_uncertainty": predict_uncertainty,
        "extra_feature_dim": extra_feature_dim,
        "use_extra_features": use_extra_features,
        "extra_feature_hidden_dim": extra_feature_hidden_dim,
        "use_gated_fusion": use_gated_fusion,
        "constrained_threshold": constrained_threshold,
        "include_presence_flags": include_presence_flags,
    }


def get_target_normalization(ckpt: dict[str, Any]) -> tuple[float, float]:
    target_mean = float(ckpt.get("target_mean", 0.0))
    target_std = float(ckpt.get("target_std", 1.0))
    if not math.isfinite(target_std) or target_std <= 0:
        target_std = 1.0
    if not math.isfinite(target_mean):
        target_mean = 0.0
    return target_mean, target_std


def get_calibration_summary(
    ckpt: dict[str, Any],
    calibration_summary_json: str | None,
) -> dict[str, Any] | None:
    if calibration_summary_json is not None:
        with open(calibration_summary_json, "r", encoding="utf-8") as f:
            return json.load(f)
    return ckpt.get("calibration_summary")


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
    if not isinstance(quantiles, dict):
        return None, None, None

    key = str(level)
    if key not in quantiles:
        try:
            available = sorted((float(k), float(v)) for k, v in quantiles.items())
        except Exception:
            return None, None, None
        if not available:
            return None, None, None
        _, radius = min(available, key=lambda kv: abs(kv[0] - level))
    else:
        radius = float(quantiles[key])

    lower = mean - radius
    upper = mean + radius
    return radius, lower, upper


def z_from_interval_level(level: float) -> float:
    mapping = {
        0.68: 1.0,
        0.80: 1.2815515655446004,
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.975: 2.241402727604947,
        0.99: 2.5758293035489004,
    }
    rounded = round(level, 3)
    if rounded in mapping:
        return mapping[rounded]
    return mapping[0.95]



# ARGS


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

    p.add_argument(
        "--require_missing_fitness",
        action="store_true",
        help="Only predict rows whose fitness is missing/blank.",
    )
    p.add_argument(
        "--min_generation",
        type=int,
        default=None,
        help="Optional minimum generation filter, e.g. 3 for future-generation prediction.",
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
        help="Emit conformal-style calibrated intervals from calibration_summary.",
    )
    p.add_argument(
        "--calibration_summary_json",
        default=None,
        help="Optional external calibration_summary.json. If omitted, tries checkpoint payload.",
    )

    p.add_argument(
        "--merge_raw_row",
        action="store_true",
        help="Start output rows from the original input row and append predictions.",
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



# MAIN


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = load_checkpoint_payload(args.checkpoint, device)
    inferred = infer_model_config_from_checkpoint(ckpt)

    # allow CLI overrides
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

    ds = FutureGenerationDataset(
        path=args.input_jsonl,
        tokenizer=tokenizer,
        evolution_config=evo_cfg,
        extra_feature_dim=ckpt_extra_dim,
        min_length=args.min_length,
        max_length=args.max_length,
        require_missing_fitness=args.require_missing_fitness,
        min_generation=args.min_generation,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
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

    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"[WARN] Unexpected checkpoint keys (first 10): {unexpected[:10]}")
    if missing:
        print(f"[WARN] Missing checkpoint keys (first 10): {missing[:10]}")

    model.eval()

    target_mean, target_std = get_target_normalization(ckpt)
    calibration_summary = get_calibration_summary(ckpt, args.calibration_summary_json)
    z_value = z_from_interval_level(args.interval_level)

    rows_out: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)

            pred = outputs["prediction"].detach().cpu()
            pred = pred * target_std + target_mean

            if "log_variance" in outputs:
                log_var = outputs["log_variance"].detach().cpu()
                log_var = log_var + (2.0 * math.log(target_std)) if target_std > 0 else log_var
                var = torch.exp(log_var)
            else:
                log_var = None
                var = None

            for i in range(pred.numel()):
                mean = float(pred[i].item())

                pred_var = float(var[i].item()) if var is not None else None
                pred_log_var = float(log_var[i].item()) if log_var is not None else None

                variance_std = variance_lower = variance_upper = None
                if args.use_variance_interval:
                    variance_std, variance_lower, variance_upper = variance_interval(
                        mean,
                        pred_var,
                        z_value=z_value,
                    )

                conf_radius = conf_lower = conf_upper = None
                if args.use_calibrated_interval:
                    conf_radius, conf_lower, conf_upper = conformal_interval(
                        mean,
                        calibration_summary,
                        level=args.interval_level,
                    )

                base_row = dict(batch["raw_row"][i]) if args.merge_raw_row else {}

                row = {
                    **base_row,
                    "id": batch["id"][i],
                    "sequence": batch["sequence"][i],
                    "generation": batch["generation"][i],
                    "family": batch["family"][i],
                    "domain": batch["domain"][i],
                    "source": batch["source"][i],
                    "predicted_fitness": mean,
                }

                if pred_var is not None:
                    row["predicted_variance"] = pred_var
                    row["predicted_log_variance"] = pred_log_var

                if variance_std is not None:
                    row["predicted_std"] = variance_std
                    row[f"variance_interval_{args.interval_level:.3f}_lower"] = variance_lower
                    row[f"variance_interval_{args.interval_level:.3f}_upper"] = variance_upper

                if conf_radius is not None:
                    row[f"calibrated_interval_{args.interval_level:.3f}_radius"] = conf_radius
                    row[f"calibrated_interval_{args.interval_level:.3f}_lower"] = conf_lower
                    row[f"calibrated_interval_{args.interval_level:.3f}_upper"] = conf_upper

                rows_out.append(row)

    save_jsonl(args.output_jsonl, rows_out)
    print(f"[DONE] wrote {len(rows_out)} predictions to {args.output_jsonl}")


if __name__ == "__main__":
    main()