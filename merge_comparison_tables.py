# merge_comparison_tables.py


from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


# IO

def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# Helpers


CORE_METRICS = [
    "pearson",
    "spearman",
    "rmse",
    "mae",
    "r2",
    "ece",
    "gaussian_nll",
    "variance_pi_coverage_95",
    "calibrated_pi_coverage_95",
    "n",
    "n_rows",
    "n_with_actual_fitness",
]

DEFAULT_COLUMN_ORDER = [
    "model_family",
    "model_name",
    "source",
    "variant",
    "baseline",
    "variant_type",
    "drop_modes",
    "disable_extra_features",
    "skip_pretrained",
    "pretrained_checkpoint",
    "fitness_checkpoint",
    "predictions_path",
    "metrics_json",
    "pearson",
    "spearman",
    "rmse",
    "mae",
    "r2",
    "ece",
    "gaussian_nll",
    "variance_pi_coverage_95",
    "calibrated_pi_coverage_95",
    "n",
    "n_rows",
    "n_with_actual_fitness",
    "rank_by_primary_metric",
]


def as_list_of_dicts(obj: Any, *, label: str) -> list[dict[str, Any]]:
    if obj is None:
        return []
    if not isinstance(obj, list):
        raise ValueError(f"{label} must be a list of objects.")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise ValueError(f"{label}[{i}] must be an object, got {type(item).__name__}")
        out.append(item)
    return out


def normalize_boolish(x: Any) -> Any:
    if isinstance(x, bool):
        return x
    return x


def normalize_drop_modes(x: Any) -> str | None:
    if x is None:
        return None
    if isinstance(x, list):
        if not x:
            return None
        return ",".join(str(v) for v in x)
    return str(x)


def pretty_internal_name(variant: str | None) -> str:
    mapping = {
        "full_model": "Full model",
        "random_init": "Random init",
        "no_evolution_features": "No evolution features",
        "no_motif_pretraining": "No motif pretraining",
        "no_structure_pretraining": "No structure pretraining",
        "no_mutation_pretraining": "No mutation pretraining",
    }
    if variant is None:
        return "Unknown"
    return mapping.get(variant, variant.replace("_", " ").strip().title())


def pretty_external_name(name: str | None) -> str:
    mapping = {
        "ernie_rna": "ERNIE-RNA",
        "rna_fm": "RNA-FM",
        "mrna_fm": "mRNA-FM",
        "rna_msm": "RNA-MSM",
    }
    if name is None:
        return "Unknown"
    return mapping.get(name, name.replace("_", " ").strip().title())


def standardize_internal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    for row in rows:
        variant = row.get("variant")
        std = dict(row)

        std["source"] = "internal"
        std["model_family"] = "ours"
        std["model_name"] = pretty_internal_name(variant)
        std["variant"] = variant
        std["baseline"] = None
        std["drop_modes"] = normalize_drop_modes(row.get("drop_modes"))
        std["disable_extra_features"] = normalize_boolish(row.get("disable_extra_features"))
        std["skip_pretrained"] = normalize_boolish(row.get("skip_pretrained"))

        out.append(std)

    return out


def standardize_external_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    for row in rows:
        baseline = row.get("baseline")
        std = dict(row)

        std["source"] = "external"
        std["model_family"] = "external_baseline"
        std["model_name"] = pretty_external_name(baseline)
        std["variant"] = None
        std["baseline"] = baseline
        std["variant_type"] = "external"
        std["drop_modes"] = None
        std["disable_extra_features"] = None
        std["skip_pretrained"] = None
        std["pretrained_checkpoint"] = None
        std["fitness_checkpoint"] = row.get("baseline_dir")
        std["predictions_path"] = row.get("predictions_path")
        std["metrics_json"] = row.get("metrics_json")

        out.append(std)

    return out


def build_long_df(
    internal_rows: list[dict[str, Any]],
    external_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = standardize_internal_rows(internal_rows) + standardize_external_rows(external_rows)
    df = pd.DataFrame(rows)

    for col in CORE_METRICS:
        if col not in df.columns:
            df[col] = pd.NA

    # coerce numeric metric columns
    for col in CORE_METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # stable column order
    final_cols = [c for c in DEFAULT_COLUMN_ORDER if c in df.columns]
    extra_cols = [c for c in df.columns if c not in final_cols]
    df = df[final_cols + extra_cols]

    return df


def add_ranks(
    df: pd.DataFrame,
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    if primary_metric not in df.columns:
        df["rank_by_primary_metric"] = pd.NA
        return df

    metric = pd.to_numeric(df[primary_metric], errors="coerce")

    ascending = not higher_is_better
    rank = metric.rank(method="min", ascending=ascending)
    df = df.copy()
    df["rank_by_primary_metric"] = rank
    return df


def build_wide_df(
    df: pd.DataFrame,
    *,
    metrics: list[str],
) -> pd.DataFrame:
    keep_cols = ["model_name", "source", "model_family", "variant", "baseline"]
    data_cols = keep_cols + [m for m in metrics if m in df.columns]

    tmp = df[data_cols].copy()

    # prefer one row per model_name; if duplicates exist, keep first
    tmp = tmp.drop_duplicates(subset=["model_name"], keep="first").reset_index(drop=True)
    return tmp


def build_paper_table(
    df: pd.DataFrame,
    *,
    metrics: list[str],
    sort_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    cols = ["model_name"] + [m for m in metrics if m in df.columns]
    out = df[cols].copy()

    if sort_metric in out.columns:
        out = out.sort_values(sort_metric, ascending=not higher_is_better, na_position="last")

    return out.reset_index(drop=True)


def build_grouped_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    if "source" in df.columns:
        for source_value, gdf in df.groupby("source", dropna=False):
            tables[f"source_{source_value}"] = gdf.reset_index(drop=True)

    if "model_family" in df.columns:
        for fam, gdf in df.groupby("model_family", dropna=False):
            tables[f"family_{fam}"] = gdf.reset_index(drop=True)

    return tables


def save_xlsx(
    path: str | Path,
    *,
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    grouped_tables: dict[str, pd.DataFrame],
) -> None:
    path = ensure_parent(path)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        long_df.to_excel(writer, index=False, sheet_name="comparison_long")
        wide_df.to_excel(writer, index=False, sheet_name="comparison_wide")
        paper_df.to_excel(writer, index=False, sheet_name="paper_table")

        for sheet_name, table in grouped_tables.items():
            safe_name = str(sheet_name)[:31]
            table.to_excel(writer, index=False, sheet_name=safe_name)



# CLI


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge internal and external experiment summaries into final comparison tables."
    )

    p.add_argument(
        "--internal_summary",
        default=None,
        help="Path to experiment_summary.json from experiment_runner.py",
    )
    p.add_argument(
        "--external_summary",
        default=None,
        help="Path to external_baseline_summary.json from external_baseline_runner.py",
    )

    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_wide_csv", required=True)
    p.add_argument("--output_xlsx", default=None)

    p.add_argument(
        "--primary_metric",
        default="pearson",
        choices=[
            "pearson",
            "spearman",
            "rmse",
            "mae",
            "r2",
            "ece",
            "gaussian_nll",
            "variance_pi_coverage_95",
            "calibrated_pi_coverage_95",
        ],
        help="Metric used for ranking and paper-table sorting.",
    )
    p.add_argument(
        "--lower_is_better",
        action="store_true",
        help="Set this for metrics like rmse, mae, ece, gaussian_nll.",
    )

    return p.parse_args()



# Main

def main() -> None:
    args = parse_args()

    if args.internal_summary is None and args.external_summary is None:
        raise ValueError("Provide at least one of --internal_summary or --external_summary")

    internal_rows: list[dict[str, Any]] = []
    external_rows: list[dict[str, Any]] = []

    if args.internal_summary is not None:
        internal_rows = as_list_of_dicts(
            load_json(args.internal_summary),
            label="internal_summary",
        )

    if args.external_summary is not None:
        external_rows = as_list_of_dicts(
            load_json(args.external_summary),
            label="external_summary",
        )

    long_df = build_long_df(internal_rows, external_rows)
    long_df = add_ranks(
        long_df,
        primary_metric=args.primary_metric,
        higher_is_better=not args.lower_is_better,
    )

    wide_df = build_wide_df(long_df, metrics=CORE_METRICS)
    paper_df = build_paper_table(
        long_df,
        metrics=[
            "pearson",
            "spearman",
            "rmse",
            "mae",
            "r2",
            "ece",
            "gaussian_nll",
            "variance_pi_coverage_95",
            "calibrated_pi_coverage_95",
        ],
        sort_metric=args.primary_metric,
        higher_is_better=not args.lower_is_better,
    )
    grouped_tables = build_grouped_tables(long_df)

    output_csv = ensure_parent(args.output_csv)
    output_wide_csv = ensure_parent(args.output_wide_csv)

    long_df.to_csv(output_csv, index=False)
    wide_df.to_csv(output_wide_csv, index=False)

    print(f"[DONE] wrote long comparison CSV to {output_csv}")
    print(f"[DONE] wrote wide comparison CSV to {output_wide_csv}")

    if args.output_xlsx is not None:
        save_xlsx(
            args.output_xlsx,
            long_df=long_df,
            wide_df=wide_df,
            paper_df=paper_df,
            grouped_tables=grouped_tables,
        )
        print(f"[DONE] wrote XLSX workbook to {args.output_xlsx}")


if __name__ == "__main__":
    main()