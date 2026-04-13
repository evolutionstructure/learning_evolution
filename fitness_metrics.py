# fitness_metrics.py


from __future__ import annotations

import math
from typing import Any

import torch


# Helpers

def _to_1d_float_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().float().reshape(-1)
    else:
        t = torch.tensor(x, dtype=torch.float32).reshape(-1)
    return t


def _safe_float(x: torch.Tensor | float | int) -> float:
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return float("nan")
        return float(x.detach().cpu().item())
    return float(x)


def _finite_pair_filter(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}")

    mask = torch.isfinite(pred) & torch.isfinite(target)
    return pred[mask], target[mask]


def _mean_centered_corrcoef(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Safe Pearson correlation for 1D tensors.
    Returns 0 if variance is zero or not enough data.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"Expected 1D tensors, got {tuple(x.shape)} and {tuple(y.shape)}")

    if x.numel() != y.numel():
        raise ValueError(f"Length mismatch: {x.numel()} vs {y.numel()}")

    n = x.numel()
    if n < 2:
        return x.new_tensor(0.0)

    x = x - x.mean()
    y = y - y.mean()

    x_var = torch.sum(x * x)
    y_var = torch.sum(y * y)

    if x_var <= 0 or y_var <= 0:
        return x.new_tensor(0.0)

    return torch.sum(x * y) / torch.sqrt(x_var * y_var)


def _average_ranks(x: torch.Tensor) -> torch.Tensor:
    """
    Tie-aware average ranks, 1-based.
    Example:
      x = [10, 20, 20, 30]
      ranks = [1, 2.5, 2.5, 4]
    """
    if x.ndim != 1:
        raise ValueError(f"_average_ranks expects 1D tensor, got {tuple(x.shape)}")

    n = x.numel()
    if n == 0:
        return x.new_empty((0,), dtype=torch.float32)

    # Stable sort
    sorted_vals, sorted_idx = torch.sort(x, stable=True)
    ranks = torch.empty(n, dtype=torch.float32, device=x.device)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1

        # average rank over [i, j)
        # ranks are 1-based
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[sorted_idx[i:j]] = avg_rank
        i = j

    return ranks


# Regression metrics

def regression_metrics(pred: Any, target: Any) -> dict[str, float]:
    pred_t = _to_1d_float_tensor(pred)
    target_t = _to_1d_float_tensor(target)

    pred_t, target_t = _finite_pair_filter(pred_t, target_t)

    if pred_t.numel() == 0:
        return {
            "n": 0.0,
            "pearson": float("nan"),
            "spearman": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
        }

    err = pred_t - target_t

    rmse = torch.sqrt(torch.mean(err * err))
    mae = torch.mean(torch.abs(err))

    mean_t = target_t.mean()
    ss_tot = torch.sum((target_t - mean_t) ** 2)
    ss_res = torch.sum(err ** 2)

    if target_t.numel() < 2 or ss_tot <= 0:
        r2 = pred_t.new_tensor(0.0)
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    pearson = _mean_centered_corrcoef(pred_t, target_t)

    pred_rank = _average_ranks(pred_t)
    target_rank = _average_ranks(target_t)
    spearman = _mean_centered_corrcoef(pred_rank, target_rank)

    return {
        "n": float(pred_t.numel()),
        "pearson": _safe_float(pearson),
        "spearman": _safe_float(spearman),
        "rmse": _safe_float(rmse),
        "mae": _safe_float(mae),
        "r2": _safe_float(r2),
    }


# Calibration

def calibration_metrics(
    pred: Any,
    var: Any,
    target: Any,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Simple regression calibration summary.

    Inputs:
      pred   : predicted mean
      var    : predicted variance (must be >= 0 ideally)
      target : ground truth

    Returns:
      ece-like score comparing average predicted std to average absolute error
      across uncertainty bins, plus summary stats.
    """
    pred_t = _to_1d_float_tensor(pred)
    var_t = _to_1d_float_tensor(var)
    target_t = _to_1d_float_tensor(target)

    if pred_t.shape != var_t.shape or pred_t.shape != target_t.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred_t.shape)} var={tuple(var_t.shape)} target={tuple(target_t.shape)}"
        )

    finite = torch.isfinite(pred_t) & torch.isfinite(var_t) & torch.isfinite(target_t)
    pred_t = pred_t[finite]
    var_t = var_t[finite]
    target_t = target_t[finite]

    if pred_t.numel() == 0:
        return {
            "n": 0.0,
            "ece": float("nan"),
            "avg_uncertainty": float("nan"),
            "avg_abs_error": float("nan"),
        }

    var_t = torch.clamp(var_t, min=0.0)
    std_t = torch.sqrt(var_t + 1e-8)
    abs_err = torch.abs(pred_t - target_t)

    max_std = std_t.max()
    if max_std <= 0:
        return {
            "n": float(pred_t.numel()),
            "ece": 0.0,
            "avg_uncertainty": _safe_float(std_t.mean()),
            "avg_abs_error": _safe_float(abs_err.mean()),
        }

    n_bins = max(1, int(n_bins))
    bins = torch.linspace(0.0, float(max_std), n_bins + 1, device=std_t.device)

    ece = std_t.new_tensor(0.0)
    total = float(pred_t.numel())

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (std_t >= bins[i]) & (std_t <= bins[i + 1])
        else:
            mask = (std_t >= bins[i]) & (std_t < bins[i + 1])

        if not mask.any():
            continue

        avg_uncert = std_t[mask].mean()
        avg_error = abs_err[mask].mean()

        weight = mask.sum().float() / total
        ece = ece + weight * torch.abs(avg_uncert - avg_error)

    return {
        "n": float(pred_t.numel()),
        "ece": _safe_float(ece),
        "avg_uncertainty": _safe_float(std_t.mean()),
        "avg_abs_error": _safe_float(abs_err.mean()),
    }


# Optional uncertainty diagnostics

def gaussian_nll_metrics(
    pred: Any,
    log_var: Any,
    target: Any,
) -> dict[str, float]:
    """
    Evaluation-only Gaussian NLL summary.
    """
    pred_t = _to_1d_float_tensor(pred)
    log_var_t = _to_1d_float_tensor(log_var)
    target_t = _to_1d_float_tensor(target)

    if pred_t.shape != log_var_t.shape or pred_t.shape != target_t.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred_t.shape)} log_var={tuple(log_var_t.shape)} target={tuple(target_t.shape)}"
        )

    finite = torch.isfinite(pred_t) & torch.isfinite(log_var_t) & torch.isfinite(target_t)
    pred_t = pred_t[finite]
    log_var_t = log_var_t[finite]
    target_t = target_t[finite]

    if pred_t.numel() == 0:
        return {
            "n": 0.0,
            "gaussian_nll": float("nan"),
            "avg_log_variance": float("nan"),
            "avg_variance": float("nan"),
        }

    log_var_t = log_var_t.clamp(-10, 10)
    var_t = torch.exp(log_var_t)
    nll = torch.mean((pred_t - target_t) ** 2 / var_t + log_var_t)

    return {
        "n": float(pred_t.numel()),
        "gaussian_nll": _safe_float(nll),
        "avg_log_variance": _safe_float(log_var_t.mean()),
        "avg_variance": _safe_float(var_t.mean()),
    }


# Quick test

if __name__ == "__main__":
    pred = torch.tensor([0.1, 0.4, 0.35, 0.8, 0.8], dtype=torch.float32)
    target = torch.tensor([0.0, 0.5, 0.3, 0.75, 0.9], dtype=torch.float32)
    var = torch.tensor([0.04, 0.09, 0.04, 0.16, 0.25], dtype=torch.float32)
    log_var = torch.log(var)

    print("Regression metrics:")
    print(regression_metrics(pred, target))

    print("\nCalibration metrics:")
    print(calibration_metrics(pred, var, target))

    print("\nGaussian NLL metrics:")
    print(gaussian_nll_metrics(pred, log_var, target))