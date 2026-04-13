
# make_figure2_ablation_impact.py


from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Constants

VARIANT_ORDER = [
    "full_model",
    "random_init",
    "no_evolution_features",
    "no_motif_pretraining",
    "no_structure_pretraining",
    "no_mutation_pretraining",
]

LABELS = {
    "full_model": "A0 Full model",
    "random_init": "A1 No pretraining",
    "no_evolution_features": "A2 No evolution features",
    "no_motif_pretraining": "A3 No motif pretraining",
    "no_structure_pretraining": "A4 No structure pretraining",
    "no_mutation_pretraining": "A5 No mutation pretraining",
}

SHORT_LABELS = {
    "random_init": "A1\nNo pretraining",
    "no_evolution_features": "A2\nNo evolution",
    "no_motif_pretraining": "A3\nNo motif",
    "no_structure_pretraining": "A4\nNo structure",
    "no_mutation_pretraining": "A5\nNo mutation",
}


# Helpers


def load_ablation_df(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "variant" not in df.columns:
        raise ValueError("Ablation CSV must contain a 'variant' column.")
    return df


def validate_metric(df: pd.DataFrame, metric: str) -> None:
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in ablation CSV.")


def build_delta_df(
    df: pd.DataFrame,
    *,
    metric: str,
    lower_is_better: bool,
) -> pd.DataFrame:
    df = df.copy()

    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df[df["variant"].isin(VARIANT_ORDER)].copy()

    if df.empty:
        raise ValueError("No recognized ablation variants found in input CSV.")

    full_row = df[df["variant"] == "full_model"]
    if full_row.empty:
        raise ValueError("Input CSV does not contain 'full_model' row.")

    full_value = full_row.iloc[0][metric]
    if pd.isna(full_value):
        raise ValueError(f"Full model metric '{metric}' is missing or non-numeric.")

    # Keep only ablations, not the full model itself
    df = df[df["variant"] != "full_model"].copy()

    if lower_is_better:
        # Example: RMSE. If ablation RMSE is worse (higher), delta should be positive.
        df["delta_vs_full"] = df[metric] - full_value
    else:
        # Example: Pearson. If ablation Pearson is worse (lower), delta should be positive.
        df["delta_vs_full"] = full_value - df[metric]

    df["ablation_label"] = df["variant"].map(SHORT_LABELS)
    df["full_model_value"] = full_value

    order_map = {v: i for i, v in enumerate(VARIANT_ORDER)}
    df["sort_key"] = df["variant"].map(order_map)
    df = df.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    return df


def metric_title(metric: str) -> str:
    mapping = {
        "pearson": "Pearson",
        "spearman": "Spearman",
        "rmse": "RMSE",
        "mae": "MAE",
        "r2": "R²",
        "ece": "ECE",
        "gaussian_nll": "Gaussian NLL",
        "variance_pi_coverage_95": "Variance PI coverage@95",
        "calibrated_pi_coverage_95": "Calibrated PI coverage@95",
    }
    return mapping.get(metric, metric)


def format_value(x: float) -> str:
    if not math.isfinite(float(x)):
        return "NA"
    return f"{float(x):.3f}"


# Plotting

def make_plot(
    df: pd.DataFrame,
    *,
    metric: str,
    lower_is_better: bool,
    output_png: str | Path,
    output_pdf: str | Path | None,
    title: str | None,
    fig_width: float,
    fig_height: float,
    dpi: int,
    annotate_bars: bool,
) -> None:
    values = df["delta_vs_full"].tolist()
    labels = df["ablation_label"].tolist()

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)

    bars = ax.bar(labels, values)

    ax.axhline(0.0, linewidth=1.2)

    metric_name = metric_title(metric)
    if title is None:
        if lower_is_better:
            title = f"Ablation impact on {metric_name} (increase vs full model)"
        else:
            title = f"Ablation impact on {metric_name} (drop vs full model)"

    ax.set_title(title, fontsize=13)

    if lower_is_better:
        ax.set_ylabel(f"Δ {metric_name} vs full model")
    else:
        ax.set_ylabel(f"Δ {metric_name} vs full model")

    ax.set_xlabel("Ablation")
    ax.grid(True, axis="y", alpha=0.25)

    if annotate_bars:
        for bar, value in zip(bars, values):
            if not math.isfinite(float(value)):
                continue
            x = bar.get_x() + bar.get_width() / 2.0
            y = bar.get_height()
            va = "bottom" if y >= 0 else "top"
            offset = 0.01 * max(1.0, max(abs(v) for v in values if math.isfinite(float(v))))
            ax.text(
                x,
                y + (offset if y >= 0 else -offset),
                format_value(value),
                ha="center",
                va=va,
                fontsize=9,
            )

    # Add full-model value as a corner note
    full_value = float(df["full_model_value"].iloc[0])
    note = f"Full model {metric_name} = {format_value(full_value)}"
    ax.text(
        0.02,
        0.98,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="0.8"),
    )

    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, bbox_inches="tight")

    if output_pdf is not None:
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, bbox_inches="tight")

    plt.close(fig)


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Publication-quality ablation impact bar chart."
    )

    p.add_argument("--ablation_csv", required=True)
    p.add_argument(
        "--metric",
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

    p.add_argument("--output_png", required=True)
    p.add_argument("--output_pdf", default=None)

    p.add_argument("--title", default=None)
    p.add_argument("--fig_width", type=float, default=8.5)
    p.add_argument("--fig_height", type=float, default=4.8)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--annotate_bars", action="store_true")

    return p.parse_args()



# Main

def main() -> None:
    args = parse_args()

    df = load_ablation_df(args.ablation_csv)
    validate_metric(df, args.metric)

    delta_df = build_delta_df(
        df,
        metric=args.metric,
        lower_is_better=args.lower_is_better,
    )

    make_plot(
        delta_df,
        metric=args.metric,
        lower_is_better=args.lower_is_better,
        output_png=args.output_png,
        output_pdf=args.output_pdf,
        title=args.title,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        dpi=args.dpi,
        annotate_bars=args.annotate_bars,
    )

    print(f"[DONE] wrote PNG to {args.output_png}")
    if args.output_pdf is not None:
        print(f"[DONE] wrote PDF to {args.output_pdf}")


if __name__ == "__main__":
    main()