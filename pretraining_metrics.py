# pretraining_metrics.py

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


IGNORE_INDEX = -100


# GENERIC HELPERS


def _safe_float(x: torch.Tensor | float | int) -> float:
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return float("nan")
        return float(x.detach().cpu().item())
    return float(x)


def _is_finite_number(x: Any) -> bool:
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _to_1d_float_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().float().reshape(-1)
    return torch.tensor(x, dtype=torch.float32).reshape(-1)


def _flatten_valid_classification(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    logits:
        token tasks: [B, L, C]
        cls tasks:   [B, C]

    labels:
        token tasks: [B, L]
        cls tasks:   [B]
    """
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
    elif logits.ndim == 2:
        labels = labels.reshape(-1)
    else:
        raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")

    valid = labels != ignore_index
    if not valid.any():
        return (
            logits.new_empty((0, logits.size(-1))),
            labels.new_empty((0,), dtype=labels.dtype),
        )

    return logits[valid], labels[valid]


def _flatten_valid_binary_matrix(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    logits: [B, L, L]
    labels: [B, L, L]
    """
    if logits.ndim != 3 or labels.ndim != 3:
        raise ValueError(
            f"Expected [B, L, L] tensors, got {tuple(logits.shape)} and {tuple(labels.shape)}"
        )

    valid = labels != ignore_index
    if not valid.any():
        return logits.new_empty((0,)), labels.new_empty((0,), dtype=labels.dtype)

    return logits[valid], labels[valid]


def _flatten_valid_regression(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    pred/target: [B, L] or any matching shape
    valid_mask: same shape, bool
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"Regression shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}"
        )

    pred = pred.reshape(-1).float()
    target = target.reshape(-1).float()

    valid = torch.isfinite(pred) & torch.isfinite(target)

    if valid_mask is not None:
        if valid_mask.shape != target.reshape_as(valid_mask).shape:
            # only check exact shape before flattening if possible
            if valid_mask.numel() != target.numel():
                raise ValueError(
                    f"valid_mask shape mismatch: pred={tuple(pred.shape)} "
                    f"target={tuple(target.shape)} valid_mask={tuple(valid_mask.shape)}"
                )
        valid = valid & valid_mask.reshape(-1).bool()

    if not valid.any():
        return pred.new_empty((0,)), target.new_empty((0,))

    return pred[valid], target[valid]


@torch.no_grad()
def compute_valid_count(
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> int:
    return int((labels != ignore_index).sum().item())


@torch.no_grad()
def compute_valid_bool_count(mask: torch.Tensor) -> int:
    return int(mask.bool().sum().item())


# CLASSIFICATION METRICS

@torch.no_grad()
def compute_masked_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> float:
    valid_logits, valid_labels = _flatten_valid_classification(logits, labels, ignore_index)
    if valid_labels.numel() == 0:
        return float("nan")

    pred = valid_logits.argmax(dim=-1)
    return _safe_float((pred == valid_labels).float().mean())


@torch.no_grad()
def compute_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> float:
    return compute_masked_accuracy(logits, labels, ignore_index)


@torch.no_grad()
def compute_macro_f1(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int = IGNORE_INDEX,
) -> float:
    valid_logits, valid_labels = _flatten_valid_classification(logits, labels, ignore_index)
    if valid_labels.numel() == 0:
        return float("nan")

    pred = valid_logits.argmax(dim=-1)
    f1s: list[float] = []

    for cls in range(num_classes):
        pred_pos = pred == cls
        true_pos = valid_labels == cls

        tp = (pred_pos & true_pos).sum().float()
        fp = (pred_pos & ~true_pos).sum().float()
        fn = (~pred_pos & true_pos).sum().float()

        denom = 2 * tp + fp + fn
        if denom.item() == 0:
            f1s.append(float("nan"))
        else:
            f1s.append(float((2 * tp) / denom))

    valid_f1s = [x for x in f1s if not math.isnan(x)]
    if not valid_f1s:
        return float("nan")
    return float(sum(valid_f1s) / len(valid_f1s))


@torch.no_grad()
def compute_topk_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int,
    ignore_index: int = IGNORE_INDEX,
) -> float:
    valid_logits, valid_labels = _flatten_valid_classification(logits, labels, ignore_index)
    if valid_labels.numel() == 0:
        return float("nan")

    k = min(k, valid_logits.size(-1))
    topk = valid_logits.topk(k=k, dim=-1).indices
    correct = (topk == valid_labels.unsqueeze(-1)).any(dim=-1).float().mean()
    return _safe_float(correct)


# REGRESSION METRICS

@torch.no_grad()
def compute_regression_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    pred_v, target_v = _flatten_valid_regression(pred, target, valid_mask)
    if pred_v.numel() == 0:
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "n": 0.0,
        }

    err = pred_v - target_v
    mse = torch.mean(err * err)
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(err))

    if pred_v.numel() < 2:
        pearson = pred_v.new_tensor(float("nan"))
    else:
        px = pred_v - pred_v.mean()
        py = target_v - target_v.mean()
        denom = torch.sqrt(torch.sum(px * px) * torch.sum(py * py))
        if denom <= 0:
            pearson = pred_v.new_tensor(float("nan"))
        else:
            pearson = torch.sum(px * py) / denom

    return {
        "mse": _safe_float(mse),
        "rmse": _safe_float(rmse),
        "mae": _safe_float(mae),
        "pearson": _safe_float(pearson),
        "n": float(pred_v.numel()),
    }


# BINARY MATRIX METRICS


@torch.no_grad()
def compute_binary_contact_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    logits: [B, L, L]
    labels: [B, L, L] with {0,1,-100}
    """
    valid_logits, valid_labels = _flatten_valid_binary_matrix(
        logits,
        labels,
        ignore_index=ignore_index,
    )
    if valid_labels.numel() == 0:
        return {
            "accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "positive_rate": float("nan"),
        }

    probs = torch.sigmoid(valid_logits)
    pred = probs >= threshold
    true = valid_labels > 0

    acc = (pred == true).float().mean()

    tp = (pred & true).sum().float()
    fp = (pred & ~true).sum().float()
    fn = (~pred & true).sum().float()

    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    denom = (2 * tp + fp + fn).clamp_min(1.0)
    f1 = (2 * tp) / denom

    return {
        "accuracy": _safe_float(acc),
        "precision": _safe_float(precision),
        "recall": _safe_float(recall),
        "f1": _safe_float(f1),
        "positive_rate": _safe_float(true.float().mean()),
    }



# CONTRASTIVE DIAGNOSTICS

@torch.no_grad()
def compute_contrastive_cosine_stats(
    z1: torch.Tensor,
    z2: torch.Tensor,
) -> dict[str, float]:
    """
    z1, z2: [B, D]
    Assumes positives are aligned by index.
    """
    if z1.ndim != 2 or z2.ndim != 2:
        raise ValueError(f"Expected [B, D] tensors, got {tuple(z1.shape)} and {tuple(z2.shape)}")
    if z1.shape != z2.shape:
        raise ValueError(f"Shape mismatch: {tuple(z1.shape)} vs {tuple(z2.shape)}")

    batch_size = z1.size(0)
    if batch_size == 0:
        return {
            "pos_cosine_mean": float("nan"),
            "neg_cosine_mean": float("nan"),
            "cosine_gap": float("nan"),
        }

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    sim = z1 @ z2.T

    pos = sim.diag()
    pos_mean = _safe_float(pos.mean())

    if batch_size == 1:
        neg_mean = float("nan")
    else:
        neg_mask = ~torch.eye(batch_size, dtype=torch.bool, device=sim.device)
        neg_vals = sim[neg_mask]
        neg_mean = _safe_float(neg_vals.mean())

    gap = float("nan")
    if math.isfinite(pos_mean) and math.isfinite(neg_mean):
        gap = pos_mean - neg_mean

    return {
        "pos_cosine_mean": pos_mean,
        "neg_cosine_mean": neg_mean,
        "cosine_gap": gap,
    }


@torch.no_grad()
def compute_vector_stats(x: torch.Tensor) -> dict[str, float]:
    if x.numel() == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    xf = x.float()
    return {
        "mean": _safe_float(xf.mean()),
        "std": _safe_float(xf.std(unbiased=False)),
        "min": _safe_float(xf.min()),
        "max": _safe_float(xf.max()),
    }


# STAGE INFERENCE

def infer_stage_mode(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> str:
    """
    Priority:
      mutation > evolution > structure > motif > foundation
    """
    if (
        "wt_input_ids" in batch
        or "mut_input_ids" in batch
        or "wt_mut_contrastive" in out
        or "mutation_ranking" in out
        or "mutation_consistency" in out
        or "pair_logits" in out
        or "pair_label" in batch
    ):
        return "mutation"

    if (
        "conservation_logits" in out
        or "gap_rate_pred" in out
        or "covariation_logits" in out
        or "conservation_labels" in batch
        or "gap_rate_labels" in batch
        or "covariation_labels" in batch
    ):
        return "evolution"

    if (
        "structure_logits" in out
        or "pairing_logits" in out
        or "contact_map_logits" in out
        or "structure_labels" in batch
        or "pairing_labels" in batch
        or "contact_map_labels" in batch
    ):
        return "structure"

    if "motif_logits" in out or "motif_labels" in batch:
        return "motif"

    return "foundation"


# STAGE-AWARE METRIC SUMMARY

@torch.no_grad()
def summarize_pretraining_metrics(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    stage_mode: str | None = None,
) -> dict[str, float]:
    if stage_mode is None:
        stage_mode = infer_stage_mode(out, batch)

    metrics: dict[str, float] = {
        "stage_mode": stage_mode,
    }

    
    # Foundation / MLM

    if "mlm_logits" in out and "mlm_labels" in batch:
        metrics["mlm_token_accuracy"] = compute_masked_accuracy(
            out["mlm_logits"].detach(),
            batch["mlm_labels"].detach(),
        )
        if "mlm" in out:
            mlm_loss = _safe_float(out["mlm"].detach())
            metrics["mlm_loss"] = mlm_loss
            if math.isfinite(mlm_loss):
                metrics["mlm_perplexity"] = float(math.exp(min(20.0, mlm_loss)))

    # Motif
    
    if "motif_logits" in out and "motif_labels" in batch:
        metrics["motif_token_accuracy"] = compute_accuracy(
            out["motif_logits"].detach(),
            batch["motif_labels"].detach(),
        )
        metrics["motif_macro_f1"] = compute_macro_f1(
            out["motif_logits"].detach(),
            batch["motif_labels"].detach(),
            num_classes=2,
        )
        metrics["motif_valid_tokens"] = float(
            compute_valid_count(batch["motif_labels"].detach())
        )
        if "motif" in out:
            metrics["motif_loss"] = _safe_float(out["motif"].detach())

    
    # Structure

    if "structure_logits" in out and "structure_labels" in batch:
        num_classes = int(out["structure_logits"].size(-1))
        metrics["structure_token_accuracy"] = compute_accuracy(
            out["structure_logits"].detach(),
            batch["structure_labels"].detach(),
        )
        metrics["structure_macro_f1"] = compute_macro_f1(
            out["structure_logits"].detach(),
            batch["structure_labels"].detach(),
            num_classes=num_classes,
        )
        metrics["structure_valid_tokens"] = float(
            compute_valid_count(batch["structure_labels"].detach())
        )
        if "structure" in out:
            metrics["structure_loss"] = _safe_float(out["structure"].detach())

    if "pairing_logits" in out and "pairing_labels" in batch:
        metrics["pairing_accuracy"] = compute_accuracy(
            out["pairing_logits"].detach(),
            batch["pairing_labels"].detach(),
        )
        metrics["pairing_macro_f1"] = compute_macro_f1(
            out["pairing_logits"].detach(),
            batch["pairing_labels"].detach(),
            num_classes=2,
        )
        metrics["pairing_valid_tokens"] = float(
            compute_valid_count(batch["pairing_labels"].detach())
        )
        if "structure_pairing" in out:
            metrics["pairing_loss"] = _safe_float(out["structure_pairing"].detach())

    if "loop_type_logits" in out and "loop_type_labels" in batch:
        num_classes = int(out["loop_type_logits"].size(-1))
        metrics["loop_type_accuracy"] = compute_accuracy(
            out["loop_type_logits"].detach(),
            batch["loop_type_labels"].detach(),
        )
        metrics["loop_type_macro_f1"] = compute_macro_f1(
            out["loop_type_logits"].detach(),
            batch["loop_type_labels"].detach(),
            num_classes=num_classes,
        )

    if "pair_distance_logits" in out and "pair_distance_labels" in batch:
        num_classes = int(out["pair_distance_logits"].size(-1))
        metrics["pair_distance_accuracy"] = compute_accuracy(
            out["pair_distance_logits"].detach(),
            batch["pair_distance_labels"].detach(),
        )
        metrics["pair_distance_macro_f1"] = compute_macro_f1(
            out["pair_distance_logits"].detach(),
            batch["pair_distance_labels"].detach(),
            num_classes=num_classes,
        )

    if "contact_map_logits" in out and "contact_map_labels" in batch:
        contact_metrics = compute_binary_contact_metrics(
            out["contact_map_logits"].detach(),
            batch["contact_map_labels"].detach(),
        )
        metrics["contact_map_accuracy"] = contact_metrics["accuracy"]
        metrics["contact_map_precision"] = contact_metrics["precision"]
        metrics["contact_map_recall"] = contact_metrics["recall"]
        metrics["contact_map_f1"] = contact_metrics["f1"]
        metrics["contact_map_positive_rate"] = contact_metrics["positive_rate"]
        metrics["contact_map_valid_cells"] = float(
            compute_valid_count(batch["contact_map_labels"].detach())
        )
        if "contact_map" in out:
            metrics["contact_map_loss"] = _safe_float(out["contact_map"].detach())

    
    # Evolution
    
    if "conservation_logits" in out and "conservation_labels" in batch:
        num_classes = int(out["conservation_logits"].size(-1))
        metrics["conservation_accuracy"] = compute_accuracy(
            out["conservation_logits"].detach(),
            batch["conservation_labels"].detach(),
        )
        metrics["conservation_macro_f1"] = compute_macro_f1(
            out["conservation_logits"].detach(),
            batch["conservation_labels"].detach(),
            num_classes=num_classes,
        )
        metrics["conservation_valid_tokens"] = float(
            compute_valid_count(batch["conservation_labels"].detach())
        )
        if "conservation" in out:
            metrics["conservation_loss"] = _safe_float(out["conservation"].detach())

    if "gap_rate_pred" in out and "gap_rate_labels" in batch:
        reg = compute_regression_metrics(
            out["gap_rate_pred"].detach(),
            batch["gap_rate_labels"].detach(),
            valid_mask=batch.get("gap_rate_valid_mask"),
        )
        metrics["gap_rate_mse"] = reg["mse"]
        metrics["gap_rate_rmse"] = reg["rmse"]
        metrics["gap_rate_mae"] = reg["mae"]
        metrics["gap_rate_pearson"] = reg["pearson"]
        metrics["gap_rate_valid_tokens"] = reg["n"]
        if "gap_rate" in out:
            metrics["gap_rate_loss"] = _safe_float(out["gap_rate"].detach())

    if "covariation_logits" in out and "covariation_labels" in batch:
        cov_metrics = compute_binary_contact_metrics(
            out["covariation_logits"].detach(),
            batch["covariation_labels"].detach(),
        )
        metrics["covariation_accuracy"] = cov_metrics["accuracy"]
        metrics["covariation_precision"] = cov_metrics["precision"]
        metrics["covariation_recall"] = cov_metrics["recall"]
        metrics["covariation_f1"] = cov_metrics["f1"]
        metrics["covariation_positive_rate"] = cov_metrics["positive_rate"]
        metrics["covariation_valid_cells"] = float(
            compute_valid_count(batch["covariation_labels"].detach())
        )
        if "covariation" in out:
            metrics["covariation_loss"] = _safe_float(out["covariation"].detach())

    # Mutation
    
    if "pair_logits" in out and "pair_label" in batch:
        metrics["pair_accuracy"] = compute_accuracy(
            out["pair_logits"].detach(),
            batch["pair_label"].detach(),
        )
        metrics["pair_macro_f1"] = compute_macro_f1(
            out["pair_logits"].detach(),
            batch["pair_label"].detach(),
            num_classes=2,
        )
        if "pair" in out:
            metrics["pair_loss"] = _safe_float(out["pair"].detach())

    if "mutation_motif_logits" in out and "motif_disruption_label" in batch:
        metrics["mutation_motif_accuracy"] = compute_accuracy(
            out["mutation_motif_logits"].detach(),
            batch["motif_disruption_label"].detach(),
        )
        metrics["mutation_motif_macro_f1"] = compute_macro_f1(
            out["mutation_motif_logits"].detach(),
            batch["motif_disruption_label"].detach(),
            num_classes=2,
        )

    if "effect_logits" in out and "effect_label" in batch:
        num_classes = int(out["effect_logits"].size(-1))
        metrics["effect_accuracy"] = compute_accuracy(
            out["effect_logits"].detach(),
            batch["effect_label"].detach(),
        )
        metrics["effect_macro_f1"] = compute_macro_f1(
            out["effect_logits"].detach(),
            batch["effect_label"].detach(),
            num_classes=num_classes,
        )

    if "site_logits" in out and "mutation_site_labels" in batch:
        site_num_classes = int(out["site_logits"].size(-1))
        metrics["mutation_site_accuracy"] = compute_accuracy(
            out["site_logits"].detach(),
            batch["mutation_site_labels"].detach(),
        )
        metrics["mutation_site_macro_f1"] = compute_macro_f1(
            out["site_logits"].detach(),
            batch["mutation_site_labels"].detach(),
            num_classes=site_num_classes,
        )

    if "mutation_ranking" in out:
        metrics["ranking_loss"] = _safe_float(out["mutation_ranking"].detach())

    if "mutation_consistency" in out:
        metrics["mutation_consistency_loss"] = _safe_float(out["mutation_consistency"].detach())

    if "wt_mut_contrastive" in out:
        metrics["wt_mut_contrastive_loss"] = _safe_float(out["wt_mut_contrastive"].detach())

    
    # Foundation contrastive cosine stats

    z1 = out.get("foundation_z1", out.get("view1_proj"))
    z2 = out.get("foundation_z2", out.get("view2_proj"))
    if z1 is not None and z2 is not None:
        ctr_metrics = compute_contrastive_cosine_stats(
            z1.detach(),
            z2.detach(),
        )
        metrics["foundation_pos_cosine_mean"] = ctr_metrics["pos_cosine_mean"]
        metrics["foundation_neg_cosine_mean"] = ctr_metrics["neg_cosine_mean"]
        metrics["foundation_cosine_gap"] = ctr_metrics["cosine_gap"]

    if "contrastive" in out:
        metrics["contrastive_loss"] = _safe_float(out["contrastive"].detach())

    
    # WT-mut contrastive cosine stats
    
    wz1 = out.get("wt_mut_z1", out.get("wt_proj"))
    wz2 = out.get("wt_mut_z2", out.get("mut_proj"))
    if wz1 is not None and wz2 is not None:
        ctr_metrics = compute_contrastive_cosine_stats(
            wz1.detach(),
            wz2.detach(),
        )
        metrics["wt_mut_pos_cosine_mean"] = ctr_metrics["pos_cosine_mean"]
        metrics["wt_mut_neg_cosine_mean"] = ctr_metrics["neg_cosine_mean"]
        metrics["wt_mut_cosine_gap"] = ctr_metrics["cosine_gap"]

    if "wt_mut_cosine" in out:
        sev_stats = compute_vector_stats(out["wt_mut_cosine"].detach())
        metrics["wt_mut_cosine_mean"] = sev_stats["mean"]
        metrics["wt_mut_cosine_std"] = sev_stats["std"]
        metrics["wt_mut_cosine_min"] = sev_stats["min"]
        metrics["wt_mut_cosine_max"] = sev_stats["max"]

    
    # Keep only finite numeric metrics except stage_mode
    
    filtered: dict[str, float] = {"stage_mode": metrics["stage_mode"]}
    for k, v in metrics.items():
        if k == "stage_mode":
            continue
        if _is_finite_number(v):
            filtered[k] = float(v)

    return filtered



# STAGE-AWARE FORMATTING HELPERS


def get_stage_metric_order(stage_mode: str) -> list[str]:
    stage_mode = str(stage_mode).lower()

    if stage_mode == "foundation":
        return [
            "mlm_loss",
            "mlm_perplexity",
            "mlm_token_accuracy",
            "contrastive_loss",
            "foundation_pos_cosine_mean",
            "foundation_neg_cosine_mean",
            "foundation_cosine_gap",
        ]

    if stage_mode == "motif":
        return [
            "motif_loss",
            "motif_token_accuracy",
            "motif_macro_f1",
            "motif_valid_tokens",
            "mlm_loss",
            "mlm_perplexity",
            "mlm_token_accuracy",
            "contrastive_loss",
            "foundation_pos_cosine_mean",
            "foundation_neg_cosine_mean",
            "foundation_cosine_gap",
        ]

    if stage_mode == "structure":
        return [
            "structure_loss",
            "structure_token_accuracy",
            "structure_macro_f1",
            "structure_valid_tokens",
            "pairing_loss",
            "pairing_accuracy",
            "pairing_macro_f1",
            "pairing_valid_tokens",
            "contact_map_loss",
            "contact_map_accuracy",
            "contact_map_precision",
            "contact_map_recall",
            "contact_map_f1",
            "contact_map_positive_rate",
            "mlm_loss",
            "mlm_perplexity",
            "mlm_token_accuracy",
            "contrastive_loss",
            "foundation_pos_cosine_mean",
            "foundation_neg_cosine_mean",
            "foundation_cosine_gap",
        ]

    if stage_mode == "evolution":
        return [
            "conservation_loss",
            "conservation_accuracy",
            "conservation_macro_f1",
            "conservation_valid_tokens",
            "gap_rate_loss",
            "gap_rate_mse",
            "gap_rate_rmse",
            "gap_rate_mae",
            "gap_rate_pearson",
            "gap_rate_valid_tokens",
            "covariation_loss",
            "covariation_accuracy",
            "covariation_precision",
            "covariation_recall",
            "covariation_f1",
            "covariation_positive_rate",
            "covariation_valid_cells",
            "mlm_loss",
            "mlm_perplexity",
            "mlm_token_accuracy",
            "contrastive_loss",
            "foundation_pos_cosine_mean",
            "foundation_neg_cosine_mean",
            "foundation_cosine_gap",
        ]

    if stage_mode == "mutation":
        return [
            "ranking_loss",
            "mutation_consistency_loss",
            "wt_mut_contrastive_loss",
            "pair_loss",
            "pair_accuracy",
            "pair_macro_f1",
            "mutation_site_accuracy",
            "mutation_site_macro_f1",
            "effect_accuracy",
            "effect_macro_f1",
            "mutation_motif_accuracy",
            "mutation_motif_macro_f1",
            "wt_mut_pos_cosine_mean",
            "wt_mut_neg_cosine_mean",
            "wt_mut_cosine_gap",
            "wt_mut_cosine_mean",
            "wt_mut_cosine_std",
        ]

    return sorted([])


def format_stage_metrics(
    metrics: dict[str, float],
    stage_mode: str | None = None,
    *,
    precision: int = 3,
    include_unordered_rest: bool = True,
) -> str:
    if stage_mode is None:
        stage_mode = str(metrics.get("stage_mode", "foundation"))

    order = get_stage_metric_order(stage_mode)
    parts: list[str] = []

    used: set[str] = set()
    for key in order:
        if key in metrics and _is_finite_number(metrics[key]):
            parts.append(f"{key}={metrics[key]:.{precision}f}")
            used.add(key)

    if include_unordered_rest:
        for key in sorted(metrics.keys()):
            if key in used or key == "stage_mode":
                continue
            value = metrics[key]
            if _is_finite_number(value):
                parts.append(f"{key}={value:.{precision}f}")

    return " ".join(parts)



# QUICK TEST


if __name__ == "__main__":
    B, L = 2, 8

    out = {
        "mlm": torch.tensor(1.23),
        "contrastive": torch.tensor(0.08),
        "mlm_logits": torch.randn(B, L, 6),
        "view1_proj": torch.randn(B, 16),
        "view2_proj": torch.randn(B, 16),
        "conservation": torch.tensor(0.7),
        "gap_rate": torch.tensor(0.15),
        "covariation": torch.tensor(0.21),
        "conservation_logits": torch.randn(B, L, 10),
        "gap_rate_pred": torch.randn(B, L),
        "covariation_logits": torch.randn(B, L, L),
    }
    batch = {
        "mlm_labels": torch.randint(0, 6, (B, L)),
        "conservation_labels": torch.randint(0, 10, (B, L)),
        "gap_rate_labels": torch.rand(B, L),
        "gap_rate_valid_mask": torch.ones(B, L, dtype=torch.bool),
        "covariation_labels": torch.randint(0, 2, (B, L, L)),
    }
    batch["mlm_labels"][0, 0] = IGNORE_INDEX
    batch["conservation_labels"][0, 0] = IGNORE_INDEX
    batch["covariation_labels"][0, 0, 0] = IGNORE_INDEX

    metrics = summarize_pretraining_metrics(out, batch, stage_mode="evolution")
    print(metrics)
    print(format_stage_metrics(metrics))