
# evaluate_blinded_fitness_spreadsheet.py


from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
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


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported input format: {suffix}. Use .csv or .xlsx")


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_table_with_sheets(
    predictions_df: pd.DataFrame,
    output_path: str,
    *,
    overall_metrics_df: pd.DataFrame | None = None,
    metrics_by_generation_df: pd.DataFrame | None = None,
    top_hits_by_generation_df: pd.DataFrame | None = None,
    generation_dfs: dict[str, pd.DataFrame] | None = None,
) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    suffix = out.suffix.lower()
    if suffix == ".csv":
        predictions_df.to_csv(out, index=False)
        return

    if suffix not in {".xlsx", ".xls"}:
        raise ValueError(f"Unsupported output format: {suffix}. Use .csv or .xlsx")

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        predictions_df.to_excel(writer, index=False, sheet_name="predictions")

        if overall_metrics_df is not None and not overall_metrics_df.empty:
            overall_metrics_df.to_excel(writer, index=False, sheet_name="overall_metrics")

        if metrics_by_generation_df is not None and not metrics_by_generation_df.empty:
            metrics_by_generation_df.to_excel(writer, index=False, sheet_name="metrics_by_generation")

        if top_hits_by_generation_df is not None and not top_hits_by_generation_df.empty:
            top_hits_by_generation_df.to_excel(writer, index=False, sheet_name="top_hits_by_generation")

        if generation_dfs:
            for sheet_name, df in generation_dfs.items():
                if df is not None and not df.empty:
                    df.to_excel(writer, index=False, sheet_name=str(sheet_name)[:31])



# Helpers

def normalize_sequence(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().upper()
    if s.lower() == "nan":
        return ""
    return "".join(s.split())


def is_known_fitness(x: Any) -> bool:
    if x is None:
        return False
    try:
        if pd.isna(x):
            return False
    except Exception:
        pass
    if isinstance(x, str) and not x.strip():
        return False
    try:
        y = float(x)
    except Exception:
        return False
    return math.isfinite(y)


def as_float_or_none(x: Any) -> float | None:
    return float(x) if is_known_fitness(x) else None


def as_int_or_default(x: Any, default: int = -1) -> int:
    try:
        if pd.isna(x):
            return default
    except Exception:
        pass
    try:
        return int(x)
    except Exception:
        return default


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


def build_overall_metrics_df(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for k, v in metrics.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append({"metric": k, "value": v})
    return pd.DataFrame(rows)


def compute_generation_summary(
    df: pd.DataFrame,
    *,
    generation_col: str,
    interval_level_pct: int,
    use_variance_interval: bool,
    use_calibrated_interval: bool,
) -> pd.DataFrame:
    if generation_col not in df.columns:
        return pd.DataFrame()

    rows = []

    for gen_value, gdf in df.groupby(generation_col, dropna=False):
        row = {"generation": gen_value, "n_rows": int(len(gdf))}
        valid = gdf[gdf["actual_fitness"].notna()].copy()
        row["n_with_actual_fitness"] = int(len(valid))

        if len(valid) > 0:
            reg = regression_metrics(valid["predicted_fitness"].tolist(), valid["actual_fitness"].tolist())
            row.update(reg)

            valid_var = (
                valid[valid["predicted_variance"].notna()].copy()
                if "predicted_variance" in valid.columns
                else pd.DataFrame()
            )
            if len(valid_var) > 0:
                row.update(
                    calibration_metrics(
                        valid_var["predicted_fitness"].tolist(),
                        valid_var["predicted_variance"].tolist(),
                        valid_var["actual_fitness"].tolist(),
                    )
                )
                row.update(
                    gaussian_nll_metrics(
                        valid_var["predicted_fitness"].tolist(),
                        valid_var["predicted_log_variance"].tolist(),
                        valid_var["actual_fitness"].tolist(),
                    )
                )

            if use_variance_interval and "covered_variance_pi" in valid.columns:
                s = valid["covered_variance_pi"].dropna()
                if len(s) > 0:
                    row[f"variance_pi_coverage_{interval_level_pct}"] = float(s.astype(float).mean())
                    row[f"variance_pi_coverage_count_{interval_level_pct}"] = int(len(s))

            if use_calibrated_interval and "covered_calibrated_pi" in valid.columns:
                s = valid["covered_calibrated_pi"].dropna()
                if len(s) > 0:
                    row[f"calibrated_pi_coverage_{interval_level_pct}"] = float(s.astype(float).mean())
                    row[f"calibrated_pi_coverage_count_{interval_level_pct}"] = int(len(s))

        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        sort_key = pd.to_numeric(out["generation"], errors="coerce")
        out = out.assign(_sort_key=sort_key).sort_values(["_sort_key", "generation"]).drop(columns=["_sort_key"])
        out = out.reset_index(drop=True)
    return out


def build_top_hits_by_generation(
    df: pd.DataFrame,
    *,
    generation_col: str,
    top_k: int,
) -> pd.DataFrame:
    if generation_col not in df.columns or "predicted_fitness" not in df.columns:
        return pd.DataFrame()

    parts = []
    for gen_value, gdf in df.groupby(generation_col, dropna=False):
        top = gdf.sort_values("predicted_fitness", ascending=False).head(top_k).copy()
        top.insert(0, "generation_group", gen_value)
        parts.append(top)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_generation_sheets(
    df: pd.DataFrame,
    *,
    generation_col: str,
) -> dict[str, pd.DataFrame]:
    if generation_col not in df.columns:
        return {}

    out: dict[str, pd.DataFrame] = {}
    for gen_value, gdf in df.groupby(generation_col, dropna=False):
        sheet_name = f"gen_{gen_value}"
        out[sheet_name] = gdf.reset_index(drop=True)
    return out


# Dataset

class SpreadsheetEvalDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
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
        sequence_col: str = "Sequences",
        fitness_col: str = "Mean_RA",
        id_col: str = "id",
        generation_col: str = "Generation",
        evolution_col: str | None = None,
    ):
        self.rows: list[dict[str, Any]] = []
        self.evolution_config = evolution_config
        self.extra_feature_dim = int(extra_feature_dim)
        self.use_extra_features = bool(use_extra_features)

        if sequence_col not in df.columns:
            raise KeyError(f"Missing required sequence column: '{sequence_col}'")

        for i, row in df.iterrows():
            seq = normalize_sequence(row.get(sequence_col, ""))
            if not seq:
                continue

            if max_length is not None:
                seq = seq[:max_length]
            if len(seq) < min_length:
                continue

            generation = as_int_or_default(row.get(generation_col, -1), default=-1)
            if min_generation is not None and generation < min_generation:
                continue
            if max_generation is not None and generation > max_generation:
                continue

            actual_fitness = as_float_or_none(row.get(fitness_col))
            if require_actual_fitness and actual_fitness is None:
                continue

            record = row.to_dict()

            evo = None
            if evolution_col is not None and evolution_col in record and record[evolution_col] is not None:
                maybe_evo = record[evolution_col]
                if isinstance(maybe_evo, str):
                    s = maybe_evo.strip()
                    if s:
                        try:
                            maybe_evo = json.loads(s)
                        except Exception:
                            maybe_evo = None
                if max_length is not None and maybe_evo is not None:
                    maybe_evo = _truncate_evolution(maybe_evo, max_length)
                evo = _validate_evolution(seq, maybe_evo, field_name="evolution") if maybe_evo is not None else None

            item: dict[str, Any] = {
                "row_index": i,
                "id": str(record.get(id_col, f"row_{i}")),
                "generation": generation,
                "sequence": seq,
                "actual_fitness": actual_fitness,
                "raw_row": record,
                "input_ids": tokenizer.encode_to_tensor(seq),
            }

            if self.use_extra_features:
                extra = _single_sequence_evolution_features(seq, evo, evolution_config)
                item["extra_features"] = _pad_feature_vector(extra, self.extra_feature_dim)

            self.rows.append(item)

        if not self.rows:
            raise ValueError("No valid rows loaded after filtering.")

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
    actuals = []
    row_indices = []
    raw_rows = []

    has_extra = any("extra_features" in x for x in batch)
    extra_features = []

    for x in batch:
        ids_t = x["input_ids"]
        L = len(ids_t)
        pad = max_len - L

        input_ids.append(torch.cat([ids_t, torch.full((pad,), pad_token_id, dtype=ids_t.dtype)]))
        attention_mask.append(torch.cat([torch.ones(L, dtype=torch.bool), torch.zeros(pad, dtype=torch.bool)]))

        ids.append(x["id"])
        seqs.append(x["sequence"])
        gens.append(x["generation"])
        actuals.append(x["actual_fitness"])
        row_indices.append(x["row_index"])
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
        "actual_fitness": actuals,
        "row_index": row_indices,
        "raw_row": raw_rows,
    }

    if has_extra:
        out["extra_features"] = torch.stack(extra_features).float()

    return out



# Args


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--input_table", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_table", required=True)
    p.add_argument("--metrics_json", default=None)

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--sequence_col", default="Sequences")
    p.add_argument("--fitness_col", default="Mean_RA")
    p.add_argument("--id_col", default="id")
    p.add_argument("--generation_col", default="Generation")
    p.add_argument(
        "--evolution_col",
        default=None,
        help="Optional column containing evolution dicts or JSON strings.",
    )

    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--min_generation", type=int, default=None)
    p.add_argument("--max_generation", type=int, default=None)
    p.add_argument("--require_actual_fitness", action="store_true")

    p.add_argument("--interval_level", type=float, default=0.95)
    p.add_argument("--use_variance_interval", action="store_true")
    p.add_argument("--use_calibrated_interval", action="store_true")
    p.add_argument("--calibration_summary_json", default=None)

    p.add_argument("--top_k_per_generation", type=int, default=25)
    p.add_argument(
        "--write_generation_sheets",
        action="store_true",
        help="When writing XLSX, add one sheet per generation.",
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

    df = load_table(args.input_table)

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

    ds = SpreadsheetEvalDataset(
        df=df,
        tokenizer=tokenizer,
        evolution_config=evo_cfg,
        extra_feature_dim=ckpt_extra_dim,
        use_extra_features=bool(model_cfg["use_extra_features"]),
        min_length=args.min_length,
        max_length=args.max_length,
        min_generation=args.min_generation,
        max_generation=args.max_generation,
        require_actual_fitness=args.require_actual_fitness,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        id_col=args.id_col,
        generation_col=args.generation_col,
        evolution_col=args.evolution_col,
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
    )

    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("Loaded checkpoint with strict=False")
    print("Missing keys:", missing[:10], "..." if len(missing) > 10 else "")
    print("Unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")

    target_mean, target_std = get_target_normalization(ckpt)
    calibration_summary = get_calibration_summary(ckpt, args.calibration_summary_json)

    model.to(device)
    model.eval()

    z_value = z_from_interval_level(args.interval_level)
    level_pct = int(round(args.interval_level * 100))

    output_rows: list[dict[str, Any]] = []
    all_pred: list[float] = []
    all_true: list[float] = []
    all_var: list[float] = []
    all_log_var: list[float] = []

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
            row = dict(batch["raw_row"][i])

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
            else:
                row["error"] = None
                row["abs_error"] = None
                row["squared_error"] = None

            if variance is not None:
                row["predicted_variance"] = float(variance)
                row["predicted_log_variance"] = float(log_variance)
                if actual is not None:
                    all_var.append(float(variance))
                    all_log_var.append(float(log_variance))
            else:
                row["predicted_variance"] = None
                row["predicted_log_variance"] = None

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

    predictions_df = pd.DataFrame(output_rows)

    metrics: dict[str, Any] = {
        "n_rows": int(len(predictions_df)),
        "n_with_actual_fitness": int(predictions_df["actual_fitness"].notna().sum()) if "actual_fitness" in predictions_df.columns else 0,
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

    overall_metrics_df = build_overall_metrics_df(metrics)
    metrics_by_generation_df = compute_generation_summary(
        predictions_df,
        generation_col=args.generation_col,
        interval_level_pct=level_pct,
        use_variance_interval=args.use_variance_interval,
        use_calibrated_interval=args.use_calibrated_interval,
    )
    top_hits_by_generation_df = build_top_hits_by_generation(
        predictions_df,
        generation_col=args.generation_col,
        top_k=args.top_k_per_generation,
    )
    generation_dfs = (
        build_generation_sheets(predictions_df, generation_col=args.generation_col)
        if args.write_generation_sheets
        else None
    )

    save_table_with_sheets(
        predictions_df=predictions_df,
        output_path=args.output_table,
        overall_metrics_df=overall_metrics_df,
        metrics_by_generation_df=metrics_by_generation_df,
        top_hits_by_generation_df=top_hits_by_generation_df,
        generation_dfs=generation_dfs,
    )

    print(f"[DONE] wrote predictions table to {args.output_table}")

    if args.metrics_json is not None:
        save_json(args.metrics_json, metrics)
        print(f"[DONE] wrote metrics JSON to {args.metrics_json}")


if __name__ == "__main__":
    main()