
# make_figure1_future_scatter.py


from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from fitness_metrics import regression_metrics


# IO

def load_predictions_jsonl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    actual = []
    pred = []

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}") from e

            y_true = row.get("actual_fitness", None)
            y_pred = row.get("predicted_fitness", None)

            if y_true is None or y_pred is None:
                continue

            try:
                y_true = float(y_true)
                y_pred = float(y_pred)
            except Exception:
                continue

            if not (math.isfinite(y_true) and math.isfinite(y_pred)):
                continue

            actual.append(y_true)
            pred.append(y_pred)

    if not actual:
        raise ValueError(f"No valid prediction pairs found in {path}")

    return np.asarray(actual, dtype=np.float64), np.asarray(pred, dtype=np.float64)



# Metrics 

def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 2:
        return 1.0, 0.0
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(slope), float(intercept)


def format_metric(x: Any, digits: int = 3) -> str:
    try:
        val = float(x)
    except Exception:
        return "NA"
    if not math.isfinite(val):
        return "NA"
    return f"{val:.{digits}f}"


def compute_limits(datasets: list[tuple[np.ndarray, np.ndarray]], pad_frac: float = 0.05) -> tuple[float, float]:
    all_vals = []
    for x, y in datasets:
        all_vals.append(x)
        all_vals.append(y)

    flat = np.concatenate(all_vals, axis=0)
    vmin = float(np.min(flat))
    vmax = float(np.max(flat))

    if vmax <= vmin:
        vmin -= 1.0
        vmax += 1.0

    span = vmax - vmin
    pad = span * pad_frac
    return vmin - pad, vmax + pad


def panel_title(label: str, metrics: dict[str, float]) -> str:
    return (
        f"{label}\n"
        f"Pearson={format_metric(metrics.get('pearson'))}   "
        f"Spearman={format_metric(metrics.get('spearman'))}   "
        f"RMSE={format_metric(metrics.get('rmse'))}"
    )


def draw_panel(
    ax,
    *,
    x: np.ndarray,
    y: np.ndarray,
    label: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    annotate_n: bool,
) -> None:
    metrics = regression_metrics(y, x)  # pred first, target second
    slope, intercept = fit_line(x, y)

    # scatter
    ax.scatter(x, y, alpha=0.45, s=18)

    # diagonal reference
    ax.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], linewidth=1.5)

    # fitted line
    xx = np.linspace(xlim[0], xlim[1], 200)
    yy = slope * xx + intercept
    ax.plot(xx, yy, linewidth=1.5, linestyle="--")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(panel_title(label, metrics), fontsize=11)
    ax.set_xlabel("True fitness")
    ax.set_ylabel("Predicted fitness")

    if annotate_n:
        n = int(metrics.get("n", len(x)))
        text = f"n={n}"
        ax.text(
            0.03,
            0.97,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="0.8"),
        )

    ax.grid(True, alpha=0.25)


# Main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Publication-quality 3-panel future-generation scatter figure."
    )

    p.add_argument("--ours", required=True, help="JSONL predictions for your full model")
    p.add_argument("--external", required=True, help="JSONL predictions for best external baseline")
    p.add_argument("--simple", required=True, help="JSONL predictions for simple baseline")

    p.add_argument("--ours_label", default="Ours")
    p.add_argument("--external_label", default="External baseline")
    p.add_argument("--simple_label", default="Simple baseline")

    p.add_argument("--output_png", required=True)
    p.add_argument("--output_pdf", default=None)

    p.add_argument("--title", default="Future-generation fitness prediction")
    p.add_argument("--fig_width", type=float, default=15.0)
    p.add_argument("--fig_height", type=float, default=5.0)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--annotate_n", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    ours_x, ours_y = load_predictions_jsonl(args.ours)
    ext_x, ext_y = load_predictions_jsonl(args.external)
    sim_x, sim_y = load_predictions_jsonl(args.simple)

    datasets = [(ours_x, ours_y), (ext_x, ext_y), (sim_x, sim_y)]
    vmin, vmax = compute_limits(datasets)
    xlim = (vmin, vmax)
    ylim = (vmin, vmax)

    fig, axes = plt.subplots(1, 3, figsize=(args.fig_width, args.fig_height), constrained_layout=True)

    draw_panel(
        axes[0],
        x=ours_x,
        y=ours_y,
        label=args.ours_label,
        xlim=xlim,
        ylim=ylim,
        annotate_n=args.annotate_n,
    )
    draw_panel(
        axes[1],
        x=ext_x,
        y=ext_y,
        label=args.external_label,
        xlim=xlim,
        ylim=ylim,
        annotate_n=args.annotate_n,
    )
    draw_panel(
        axes[2],
        x=sim_x,
        y=sim_y,
        label=args.simple_label,
        xlim=xlim,
        ylim=ylim,
        annotate_n=args.annotate_n,
    )

    fig.suptitle(args.title, fontsize=14)

    output_png = Path(args.output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=args.dpi, bbox_inches="tight")

    if args.output_pdf is not None:
        output_pdf = Path(args.output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, bbox_inches="tight")

    plt.close(fig)

    print(f"[DONE] wrote PNG to {output_png}")
    if args.output_pdf is not None:
        print(f"[DONE] wrote PDF to {args.output_pdf}")


if __name__ == "__main__":
    main()