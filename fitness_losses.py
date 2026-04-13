# fitness_losses.py

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# CONFIG

@dataclass(frozen=True)
class FitnessLossConfig:
    # regression
    loss_type: str = "gaussian_nll"  # "mse" or "gaussian_nll"

    # ranking
    ranking_weight: float = 0.4
    ranking_loss_type: str = "logistic"  # "logistic" or "margin"
    ranking_margin: float = 0.1

    # grouping
    rank_within_generations_only: bool = False

    # uncertainty
    uncertainty_weight: float = 0.01  # regularization


# Regression

def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def gaussian_nll_loss(
    pred: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Stable Gaussian NLL:
    L = (x - μ)^2 / σ^2 + log σ^2
    """
    log_var = log_var.clamp(-10, 10)
    var = torch.exp(log_var)

    return torch.mean((pred - target) ** 2 / var + log_var)


# Ranking (SOTA)

def pairwise_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    group_ids: torch.Tensor | None = None,
    loss_type: str = "logistic",
    margin: float = 0.1,
) -> torch.Tensor:
    """
    Efficient pairwise ranking.

    Supports:
    - global ranking
    - group-constrained ranking (e.g. within generation)
    """

    # pairwise diffs
    diff_pred = pred[:, None] - pred[None, :]
    diff_true = target[:, None] - target[None, :]

    # only consider ordered pairs
    mask = diff_true > 0

    # optional grouping
    if group_ids is not None:
        same = group_ids[:, None] == group_ids[None, :]
        mask = mask & same

    if not mask.any():
        return pred.new_tensor(0.0)

    selected_pred = diff_pred[mask]

    if loss_type == "logistic":
        # smooth + stable
        loss = F.softplus(-selected_pred).mean()

    elif loss_type == "margin":
        # hinge-style
        loss = torch.clamp(margin - selected_pred, min=0).mean()

    else:
        raise ValueError(f"Unknown ranking loss: {loss_type}")

    return loss


#  Uncertainty regularization

def uncertainty_regularization(log_var: torch.Tensor) -> torch.Tensor:
    """
    Prevents variance explosion or collapse.
    Encourages reasonable uncertainty scale.
    """
    return torch.mean(torch.exp(log_var))


# Main loss

def compute_fitness_loss(
    outputs: dict,
    target: torch.Tensor,
    config: FitnessLossConfig,
    group_ids: torch.Tensor | None = None,
) -> dict:

    pred = outputs["prediction"]

    
    # Regression
    
    if config.loss_type == "mse":
        reg_loss = mse_loss(pred, target)

    elif config.loss_type == "gaussian_nll":
        log_var = outputs.get("log_variance")
        if log_var is None:
            raise ValueError("log_variance required for gaussian_nll")

        reg_loss = gaussian_nll_loss(pred, log_var, target)

    else:
        raise ValueError(config.loss_type)

    
    # Ranking

    rank_loss = pairwise_ranking_loss(
        pred,
        target,
        group_ids=group_ids if config.rank_within_generations_only else None,
        loss_type=config.ranking_loss_type,
        margin=config.ranking_margin,
    )


    # Uncertainty regularization
    
    if "log_variance" in outputs and outputs["log_variance"] is not None:
        unc_loss = uncertainty_regularization(outputs["log_variance"])
    else:
        unc_loss = pred.new_tensor(0.0)

    
    # Combine
    
    total = (
        reg_loss
        + config.ranking_weight * rank_loss
        + config.uncertainty_weight * unc_loss
    )

    return {
        "loss": total,
        "regression_loss": reg_loss.detach(),
        "ranking_loss": rank_loss.detach(),
        "uncertainty_loss": unc_loss.detach(),
    }