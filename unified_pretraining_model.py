# unified_pretraining_model.py

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import NucleotideTokenizer
from model import GenomicModel, GenomicModelConfig


IGNORE_INDEX = -100


# LOSS CONFIG
#

@dataclass(frozen=True)
class UnifiedLossConfig:
    mlm_weight: float = 0.0
    foundation_contrastive_weight: float = 0.0

    structure_weight: float = 0.0
    structure_pairing_weight: float = 0.0
    contact_map_weight: float = 0.0

    motif_weight: float = 0.0

    conservation_weight: float = 0.0
    gap_rate_weight: float = 0.0
    covariation_weight: float = 0.0

    wt_mut_contrastive_weight: float = 0.0
    pair_weight: float = 0.0
    mutation_ranking_weight: float = 0.0
    mutation_consistency_weight: float = 0.0

    temperature: float = 0.07
    ranking_margin: float = 0.1


# MODEL CONFIG


@dataclass(frozen=True)
class UnifiedPretrainingConfig:
    backbone: GenomicModelConfig = GenomicModelConfig()
    proj_dim: int = 128


# ============================================================
# HEADS
# ============================================================

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class TokenHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TokenRegressionHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class ContactHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        logits = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        return 0.5 * (logits + logits.transpose(-2, -1))


class PairClassifier(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Linear(dim, 2),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat([a, b, torch.abs(a - b), a * b], dim=-1)
        return self.net(x)


# SAFE LOSSES

def safe_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits_flat = logits.reshape(-1, logits.size(-1))
    labels_flat = labels.reshape(-1)

    valid = labels_flat != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0.0

    return F.cross_entropy(logits_flat[valid], labels_flat[valid])


def safe_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    BCE with IGNORE_INDEX masking.
    labels may be float or long; valid values are expected in {0,1}.
    """
    valid = labels != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0.0

    logits_valid = logits[valid]
    labels_valid = labels[valid].float()
    return F.binary_cross_entropy_with_logits(logits_valid, labels_valid)


def safe_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(target)
    if not valid.any():
        return pred.sum() * 0.0

    return F.mse_loss(pred[valid], target[valid])


def safe_pair_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.reshape(-1).long()
    valid = labels != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid])


def safe_info_nce(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if z1.ndim != 2 or z2.ndim != 2 or z1.shape != z2.shape:
        raise ValueError(f"Expected matching [B, D] embeddings, got {tuple(z1.shape)} and {tuple(z2.shape)}")

    bsz = z1.size(0)
    if bsz <= 1:
        return z1.sum() * 0.0

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    logits_12 = (z1 @ z2.transpose(0, 1)) / max(float(temperature), 1e-8)
    logits_21 = (z2 @ z1.transpose(0, 1)) / max(float(temperature), 1e-8)
    targets = torch.arange(bsz, device=z1.device)

    loss_12 = F.cross_entropy(logits_12, targets)
    loss_21 = F.cross_entropy(logits_21, targets)
    return 0.5 * (loss_12 + loss_21)


def safe_margin_ranking(
    a: torch.Tensor,
    b: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        base = a if a.numel() > 0 else b
        return base.sum() * 0.0
    if a.shape != b.shape:
        raise ValueError(f"Ranking tensors must match, got {tuple(a.shape)} and {tuple(b.shape)}")
    return torch.clamp(float(margin) - (a - b), min=0.0).mean()


# MODEL


class UnifiedPretrainingModel(nn.Module):
    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: UnifiedPretrainingConfig = UnifiedPretrainingConfig(),
    ):
        super().__init__()

        self.encoder = GenomicModel(tokenizer, config.backbone)
        d_model = config.backbone.embedding.d_model

        self.mlm_head = TokenHead(d_model, tokenizer.vocab_size)

        self.motif_head = TokenHead(d_model, 2)
        self.structure_head = TokenHead(d_model, 3)
        self.pairing_head = TokenHead(d_model, 2)
        self.contact_head = ContactHead(d_model)

        self.conservation_head = TokenRegressionHead(d_model)
        self.gap_rate_head = TokenRegressionHead(d_model)
        self.covariation_head = ContactHead(d_model)

        self.projection = ProjectionHead(d_model, config.proj_dim)
        self.pair_classifier = PairClassifier(d_model)

    
    # FORWARD
    

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        enc = self.encoder(
            batch["input_ids"],
            batch["attention_mask"],
            structure_bias=batch.get("structure_attention_bias"),
        )

        out: dict[str, torch.Tensor] = {
            "hidden": enc["last_hidden_state"],
            "pooled": enc["pooled_output"],
        }

        out["mlm_logits"] = self.mlm_head(out["hidden"])

        if "motif_labels" in batch:
            out["motif_logits"] = self.motif_head(out["hidden"])

        if "structure_labels" in batch:
            out["structure_logits"] = self.structure_head(out["hidden"])

        if "pairing_labels" in batch:
            out["pairing_logits"] = self.pairing_head(out["hidden"])

        if "contact_map_labels" in batch:
            out["contact_logits"] = self.contact_head(out["hidden"])

        if "conservation_labels" in batch:
            out["conservation_pred"] = self.conservation_head(out["hidden"])

        if "gap_rate_labels" in batch:
            out["gap_rate_pred"] = self.gap_rate_head(out["hidden"])

        if "covariation_labels" in batch:
            out["covariation_logits"] = self.covariation_head(out["hidden"])

        if "view2_ids" in batch and "view2_attention_mask" in batch:
            enc2 = self.encoder(
                batch["view2_ids"],
                batch["view2_attention_mask"],
            )
            out["pooled_view2"] = enc2["pooled_output"]

        if "input_ids_2" in batch and "attention_mask_2" in batch:
            enc2 = self.encoder(
                batch["input_ids_2"],
                batch["attention_mask_2"],
            )
            out["pooled_view2"] = enc2["pooled_output"]

        if "mut_input_ids" in batch and "mut_attention_mask" in batch:
            mut_enc = self.encoder(
                batch["mut_input_ids"],
                batch["mut_attention_mask"],
            )
            out["mut_pooled"] = mut_enc["pooled_output"]

        return out

    
    # LOSS
    

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict,
        cfg: UnifiedLossConfig,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss = outputs["hidden"].sum() * 0.0
        logs: dict[str, float] = {}

        # MLM
        if cfg.mlm_weight > 0 and "mlm_labels" in batch and "mlm_logits" in outputs:
            l = safe_ce(outputs["mlm_logits"], batch["mlm_labels"])
            loss = loss + cfg.mlm_weight * l
            logs["mlm"] = float(l.detach().cpu())

        # Foundation contrastive
        if cfg.foundation_contrastive_weight > 0 and "pooled_view2" in outputs:
            l = safe_info_nce(
                outputs["pooled"],
                outputs["pooled_view2"],
                cfg.temperature,
            )
            loss = loss + cfg.foundation_contrastive_weight * l
            logs["foundation_contrastive"] = float(l.detach().cpu())

        # Motif
        if cfg.motif_weight > 0 and "motif_labels" in batch and "motif_logits" in outputs:
            l = safe_ce(outputs["motif_logits"], batch["motif_labels"])
            loss = loss + cfg.motif_weight * l
            logs["motif"] = float(l.detach().cpu())

        # Structure
        if cfg.structure_weight > 0 and "structure_labels" in batch and "structure_logits" in outputs:
            l = safe_ce(outputs["structure_logits"], batch["structure_labels"])
            loss = loss + cfg.structure_weight * l
            logs["structure"] = float(l.detach().cpu())

        # Pairing
        if cfg.structure_pairing_weight > 0 and "pairing_labels" in batch and "pairing_logits" in outputs:
            l = safe_ce(outputs["pairing_logits"], batch["pairing_labels"])
            loss = loss + cfg.structure_pairing_weight * l
            logs["pairing"] = float(l.detach().cpu())

        # Contact map
        if cfg.contact_map_weight > 0 and "contact_map_labels" in batch and "contact_logits" in outputs:
            l = safe_bce(outputs["contact_logits"], batch["contact_map_labels"])
            loss = loss + cfg.contact_map_weight * l
            logs["contact_map"] = float(l.detach().cpu())

        # Conservation regression
        if cfg.conservation_weight > 0 and "conservation_labels" in batch and "conservation_pred" in outputs:
            pred = outputs["conservation_pred"]
            target = batch["conservation_labels"].float()

            if "conservation_valid_mask" in batch:
                mask = batch["conservation_valid_mask"].bool()
                if pred.shape != target.shape:
                    raise ValueError(
                        f"conservation_pred shape {tuple(pred.shape)} != conservation_labels {tuple(target.shape)}"
                    )
                valid = mask & torch.isfinite(target)
                if valid.any():
                    l = F.mse_loss(pred[valid], target[valid])
                else:
                    l = pred.sum() * 0.0
            else:
                l = safe_mse(pred, target)

            loss = loss + cfg.conservation_weight * l
            logs["conservation"] = float(l.detach().cpu())

        # Gap rate regression
        if cfg.gap_rate_weight > 0 and "gap_rate_labels" in batch and "gap_rate_pred" in outputs:
            pred = outputs["gap_rate_pred"]
            target = batch["gap_rate_labels"].float()

            if "gap_rate_valid_mask" in batch:
                mask = batch["gap_rate_valid_mask"].bool()
                if pred.shape != target.shape:
                    raise ValueError(f"gap_rate_pred shape {tuple(pred.shape)} != gap_rate_labels {tuple(target.shape)}")
                valid = mask & torch.isfinite(target)
                if valid.any():
                    l = F.mse_loss(pred[valid], target[valid])
                else:
                    l = pred.sum() * 0.0
            else:
                l = safe_mse(pred, target)

            loss = loss + cfg.gap_rate_weight * l
            logs["gap_rate"] = float(l.detach().cpu())

        # Covariation BCE
        if cfg.covariation_weight > 0 and "covariation_labels" in batch and "covariation_logits" in outputs:
            logits = outputs["covariation_logits"]
            labels = batch["covariation_labels"].float()  # critical dtype fix
            l = safe_bce(logits, labels)
            loss = loss + cfg.covariation_weight * l
            logs["covariation"] = float(l.detach().cpu())

        # WT/MUT contrastive
        if cfg.wt_mut_contrastive_weight > 0 and "mut_pooled" in outputs:
            l = safe_info_nce(
                outputs["pooled"],
                outputs["mut_pooled"],
                cfg.temperature,
            )
            loss = loss + cfg.wt_mut_contrastive_weight * l
            logs["wt_mut_contrastive"] = float(l.detach().cpu())

        # Pair classification
        if cfg.pair_weight > 0 and "mut_pooled" in outputs and "pair_labels" in batch:
            logits = self.pair_classifier(outputs["pooled"], outputs["mut_pooled"])
            l = safe_pair_ce(logits, batch["pair_labels"])
            loss = loss + cfg.pair_weight * l
            logs["pair"] = float(l.detach().cpu())

        # Mutation ranking
        if cfg.mutation_ranking_weight > 0 and "mut_pooled" in outputs and "ranking_labels" in batch:
            labels = batch["ranking_labels"].reshape(-1)
            valid = labels != IGNORE_INDEX

            if valid.any():
                wt_score = outputs["pooled"].reshape(outputs["pooled"].size(0), -1).mean(dim=-1)
                mut_score = outputs["mut_pooled"].reshape(outputs["mut_pooled"].size(0), -1).mean(dim=-1)

                wt_score = wt_score[valid]
                mut_score = mut_score[valid]
                rank_dir = labels[valid].float()

                a = torch.where(rank_dir > 0, wt_score, mut_score)
                b = torch.where(rank_dir > 0, mut_score, wt_score)

                l = safe_margin_ranking(a, b, cfg.ranking_margin)
            else:
                l = outputs["pooled"].sum() * 0.0

            loss = loss + cfg.mutation_ranking_weight * l
            logs["mutation_ranking"] = float(l.detach().cpu())

        # Mutation consistency
        if cfg.mutation_consistency_weight > 0 and "mut_pooled" in outputs:
            l = F.mse_loss(
                F.normalize(outputs["pooled"], dim=-1),
                F.normalize(outputs["mut_pooled"], dim=-1),
            )
            loss = loss + cfg.mutation_consistency_weight * l
            logs["mutation_consistency"] = float(l.detach().cpu())

        return loss, logs