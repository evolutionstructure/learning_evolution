
# merge_ablation_tables.py

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


# Constants

ABLATION_ORDER = [
    "full_model",
    "random_init",
    "no_evolution_features",
    "no_motif_pretraining",
    "no_structure_pretraining",
    "no_mutation_pretraining",
]

ABLATION_LABELS = {
    "full_model": "A0 Full model",
    "random_init": "A1 No pretraining",
    "no_evolution_features": "A2 No evolution features",
    "no_motif_pretraining": "A3 No motif pretraining",
    "no_structure_pretraining": "A4 No structure pretraining",
    "no_mutation_pretraining": "A5 No mutation pretraining",
}

ABLATION_SHORT = {
    "full_model": "A0",
    "random_init": "A1",
    "no_evolution_features": "A2",
    "no_motif_pretraining": "A3",
    "no_structure_pretraining": "A4",
    "no_mutation_pretraining": "A5",
}

CORE_VARIANTS = [
    "full_model",
    "random_init",
    "no_evolution_features",
]

BIO_VARIANTS = [
    "full_model",
    "no_motif_pretraining",
    "no_structure_pretraining",
    "no_mutation_pretraining",
]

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

MAIN_TABLE_METRICS = [
    "pearson",
    "spearman",
    "rmse",
    "mae",
    "r2",
]



# IO

def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# Helpers

def as_list_of_dicts(obj: Any, *, label: str) -> list[dict[str, Any]]:
    if not isinstance(obj, list):
        raise ValueError(f"{label} must be a list of objects.")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise ValueError(f"{label}[{i}] must be an object, got {type(item).__name__}")
        out.append(item)
    return out


def to_numeric_if_present(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def variant_sort_key(variant: str) -> int:
    try:
        return ABLATION_ORDER.index(variant)
    except ValueError:
        return 10_000


def build_ablation_long_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    filtered = []
    for row in rows:
        variant = row.get("variant")
        if variant not in ABLATION_ORDER:
            continue

        item = dict(row)
        item["ablation_id"] = ABLATION_SHORT[variant]
        item["ablation_label"] = ABLATION_LABELS[variant]
        item["table_group"] = (
            "core_system" if variant in CORE_VARIANTS
            else "biological_supervision" if variant in BIO_VARIANTS
            else "other"
        )
        drop_modes = item.get("drop_modes")
        if isinstance(drop_modes, list):
            item["drop_modes"] = ",".join(str(x) for x in drop_modes) if drop_modes else None
        filtered.append(item)

    if not filtered:
        raise ValueError(
            "No matching ablation variants found in internal summary. "
            "Expected variants: "
            + ", ".join(ABLATION_ORDER)
        )

    df = pd.DataFrame(filtered)
    df = to_numeric_if_present(df, CORE_METRICS)

    df["variant_sort"] = df["variant"].map(variant_sort_key)
    df = df.sort_values(["variant_sort", "variant"]).drop(columns=["variant_sort"]).reset_index(drop=True)

    preferred_cols = [
        "ablation_id",
        "ablation_label",
        "variant",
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
        "table_group",
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    return df[ordered + extras]


def add_rank(
    df: pd.DataFrame,
    *,
    primary_metric: str,
    higher_is_better: bool,
    rank_col: str,
) -> pd.DataFrame:
    df = df.copy()
    if primary_metric not in df.columns:
        df[rank_col] = pd.NA
        return df

    metric = pd.to_numeric(df[primary_metric], errors="coerce")
    df[rank_col] = metric.rank(method="min", ascending=not higher_is_better)
    return df


def sort_table(
    df: pd.DataFrame,
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    if primary_metric not in df.columns:
        return df.reset_index(drop=True)
    return df.sort_values(
        primary_metric,
        ascending=not higher_is_better,
        na_position="last",
    ).reset_index(drop=True)


def build_paper_table(
    df: pd.DataFrame,
    *,
    variants: list[str],
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    subset = df[df["variant"].isin(variants)].copy()

    cols = ["ablation_id", "ablation_label"] + [m for m in MAIN_TABLE_METRICS if m in subset.columns]
    subset = subset[cols]

    subset = sort_table(
        subset,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )
    return subset


def build_detailed_table(
    df: pd.DataFrame,
    *,
    variants: list[str],
    primary_metric: str,
    higher_is_better: bool,
) -> pd.DataFrame:
    subset = df[df["variant"].isin(variants)].copy()

    cols = [
        "ablation_id",
        "ablation_label",
        "variant",
        "variant_type",
        "drop_modes",
        "disable_extra_features",
        "skip_pretrained",
    ] + [m for m in CORE_METRICS if m in subset.columns]

    cols = [c for c in cols if c in subset.columns]
    subset = subset[cols]

    subset = add_rank(
        subset,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        rank_col="rank_by_primary_metric",
    )

    subset = sort_table(
        subset,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )
    return subset


def save_xlsx(
    path: str | Path,
    *,
    long_df: pd.DataFrame,
    core_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    core_paper_df: pd.DataFrame,
    bio_paper_df: pd.DataFrame,
) -> None:
    path = ensure_parent(path)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        long_df.to_excel(writer, index=False, sheet_name="ablation_long")
        core_df.to_excel(writer, index=False, sheet_name="core_ablation")
        bio_df.to_excel(writer, index=False, sheet_name="biological_ablation")
        core_paper_df.to_excel(writer, index=False, sheet_name="core_paper_table")
        bio_paper_df.to_excel(writer, index=False, sheet_name="bio_paper_table")


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge internal ablation results into clean core and biological ablation tables."
    )

    p.add_argument("--internal_summary", required=True)
    p.add_argument("--output_long_csv", required=True)
    p.add_argument("--output_core_csv", required=True)
    p.add_argument("--output_bio_csv", required=True)

    p.add_argument("--output_core_paper_csv", default=None)
    p.add_argument("--output_bio_paper_csv", default=None)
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

    rows = as_list_of_dicts(load_json(args.internal_summary), label="internal_summary")

    long_df = build_ablation_long_df(rows)

    higher_is_better = not args.lower_is_better

    core_df = build_detailed_table(
        long_df,
        variants=CORE_VARIANTS,
        primary_metric=args.primary_metric,
        higher_is_better=higher_is_better,
    )

    bio_df = build_detailed_table(
        long_df,
        variants=BIO_VARIANTS,
        primary_metric=args.primary_metric,
        higher_is_better=higher_is_better,
    )

    core_paper_df = build_paper_table(
        long_df,
        variants=CORE_VARIANTS,
        primary_metric=args.primary_metric,
        higher_is_better=higher_is_better,
    )

    bio_paper_df = build_paper_table(
        long_df,
        variants=BIO_VARIANTS,
        primary_metric=args.primary_metric,
        higher_is_better=higher_is_better,
    )

    output_long_csv = ensure_parent(args.output_long_csv)
    output_core_csv = ensure_parent(args.output_core_csv)
    output_bio_csv = ensure_parent(args.output_bio_csv)

    long_df.to_csv(output_long_csv, index=False)
    core_df.to_csv(output_core_csv, index=False)
    bio_df.to_csv(output_bio_csv, index=False)

    print(f"[DONE] wrote ablation long CSV to {output_long_csv}")
    print(f"[DONE] wrote core ablation CSV to {output_core_csv}")
    print(f"[DONE] wrote biological ablation CSV to {output_bio_csv}")

    if args.output_core_paper_csv is not None:
        output_core_paper_csv = ensure_parent(args.output_core_paper_csv)
        core_paper_df.to_csv(output_core_paper_csv, index=False)
        print(f"[DONE] wrote core paper table CSV to {output_core_paper_csv}")

    if args.output_bio_paper_csv is not None:
        output_bio_paper_csv = ensure_parent(args.output_bio_paper_csv)
        bio_paper_df.to_csv(output_bio_paper_csv, index=False)
        print(f"[DONE] wrote biological paper table CSV to {output_bio_paper_csv}")

    if args.output_xlsx is not None:
        save_xlsx(
            args.output_xlsx,
            long_df=long_df,
            core_df=core_df,
            bio_df=bio_df,
            core_paper_df=core_paper_df,
            bio_paper_df=bio_paper_df,
        )
        print(f"[DONE] wrote ablation workbook to {args.output_xlsx}")


if __name__ == "__main__":
    main()