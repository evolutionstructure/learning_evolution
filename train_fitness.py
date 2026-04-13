# train_fitness.py 

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tokenizer import NucleotideTokenizer, TokenizerConfig
from model import GenomicModel, GenomicModelConfig
from embeddings import EmbeddingConfig
from cnn import CNNConfig
from transformer_encoder import TransformerConfig

from fitness_head import FitnessHead, FitnessHeadConfig
from fitness_losses import compute_fitness_loss, FitnessLossConfig
from fitness_metrics import regression_metrics

from fitness_dataset import FitnessDataset
from fitness_collator import fitness_collate_fn
from fitness_checkpoint_utils import load_pretrained_encoder_into_fitness_model


# SEED

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# HELPERS

def maybe_denormalize(
    x: torch.Tensor,
    *,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> torch.Tensor:
    if mean is None or std is None:
        return x
    return x * std.to(x.device) + mean.to(x.device)


# MODEL

class FitnessPredictionModel(nn.Module):
    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        head_type: str = "transformer",
    ):
        super().__init__()

        if head_type not in {"transformer", "cnn", "fused"}:
            raise ValueError(
                f"Unsupported head_type='{head_type}'. "
                "Expected one of: transformer, cnn, fused"
            )

        self.head_type = head_type
        d_model = 256

        self.encoder = GenomicModel(
            tokenizer=tokenizer,
            config=GenomicModelConfig(
                embedding=EmbeddingConfig(d_model=d_model),
                cnn=CNNConfig(d_model=d_model, hidden_dim=d_model),
                transformer=TransformerConfig(
                    d_model=d_model,
                    num_heads=8,
                    num_layers=8,
                ),
                num_global_tokens=2,
            ),
        )

        self.head = FitnessHead(
            FitnessHeadConfig(
                token_dim=d_model,
                pooled_dim=d_model,
                hidden_dim=512,
                predict_uncertainty=True,
                use_attention_pooling=True,
            )
        )

        self.fused_pool_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def _run_cnn_branch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder.embedding(input_ids)                      # [B, L, D]
        x = self.encoder.cnn(x, attention_mask=attention_mask)    # [B, L, D]

        mask_f = attention_mask.unsqueeze(-1).to(x.dtype)         # [B, L, 1]
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        return x, pooled

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        if self.head_type == "transformer":
            enc = self.encoder(input_ids, attention_mask)
            return self.head(
                pooled_output=enc["pooled_output"],
                last_hidden_state=enc["last_hidden_state"],
                attention_mask=attention_mask,
            )

        if self.head_type == "cnn":
            cnn_hidden, cnn_pooled = self._run_cnn_branch(input_ids, attention_mask)
            return self.head(
                pooled_output=cnn_pooled,
                last_hidden_state=cnn_hidden,
                attention_mask=attention_mask,
            )

        enc = self.encoder(input_ids, attention_mask)
        cnn_hidden, cnn_pooled = self._run_cnn_branch(input_ids, attention_mask)

        fused_pooled = self.fused_pool_proj(
            torch.cat([enc["pooled_output"], cnn_pooled], dim=-1)
        )

        return self.head(
            pooled_output=fused_pooled,
            last_hidden_state=enc["last_hidden_state"],
            attention_mask=attention_mask,
        )


# TRAIN

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    loss_cfg: FitnessLossConfig,
    grad_clip: float,
) -> float:
    model.train()

    total_loss = 0.0
    steps = 0

    for batch in loader:
        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(batch)

            loss_dict = compute_fitness_loss(
                outputs=outputs,
                target=batch["target"],
                config=loss_cfg,
                group_ids=batch.get("generation"),
            )
            loss = loss_dict["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu())
        steps += 1

    return total_loss / max(1, steps)


# EVAL

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    target_mean: torch.Tensor | None = None,
    target_std: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    Computes metrics on the original target scale.

    Dataset targets may be normalized during training. For evaluation,
    both predictions and targets are mapped back to the raw fitness scale
    before computing regression metrics.
    """
    model.eval()

    preds = []
    targets = []

    for batch in loader:
        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        outputs = model(batch)

        pred = outputs["prediction"]
        target = batch["target"]

        pred = maybe_denormalize(
            pred,
            mean=target_mean,
            std=target_std,
        )
        target = maybe_denormalize(
            target,
            mean=target_mean,
            std=target_std,
        )

        preds.append(pred.detach().cpu())
        targets.append(target.detach().cpu())

    preds_t = torch.cat(preds)
    targets_t = torch.cat(targets)

    return regression_metrics(preds_t, targets_t)


# MAIN

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--val_jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--freeze_encoder_epochs", type=int, default=0)

    parser.add_argument(
        "--head_type",
        default="transformer",
        choices=["transformer", "cnn", "fused"],
        help="Which downstream prediction head to use.",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device)
    tokenizer = NucleotideTokenizer(TokenizerConfig())

    train_data = FitnessDataset(args.train_jsonl, tokenizer)
    val_data = FitnessDataset(args.val_jsonl, tokenizer)

    # Use train-set normalization stats for evaluation and checkpoint export.
    target_mean = getattr(train_data, "mean", None)
    target_std = getattr(train_data, "std", None)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: fitness_collate_fn(batch, tokenizer.pad_token_id),
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: fitness_collate_fn(batch, tokenizer.pad_token_id),
    )

    model = FitnessPredictionModel(
        tokenizer=tokenizer,
        head_type=args.head_type,
    ).to(device)

    if args.checkpoint.lower() != "none":
        load_pretrained_encoder_into_fitness_model(model.encoder, args.checkpoint)
    else:
        print("Running WITHOUT pretrained encoder (scratch baseline)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    loss_cfg = FitnessLossConfig(
        loss_type="gaussian_nll",
        ranking_weight=0.6,
        uncertainty_weight=0.01,
        ranking_loss_type="logistic",
    )

    if args.freeze_encoder_epochs > 0:
        for p in model.encoder.parameters():
            p.requires_grad = False

    best_score = -1e9
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        if epoch == args.freeze_encoder_epochs:
            for p in model.encoder.parameters():
                p.requires_grad = True

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            loss_cfg,
            grad_clip=1.0,
        )

        metrics = evaluate(
            model,
            val_loader,
            device,
            target_mean=target_mean,
            target_std=target_std,
        )

        print(f"Epoch {epoch + 1}")
        print(f"Head Type: {args.head_type}")
        print(f"Train Loss: {train_loss:.4f}")
        print(metrics)

        if metrics["pearson"] > best_score:
            best_score = metrics["pearson"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "head_type": args.head_type,
                    "target_mean": (
                        float(target_mean.detach().cpu().item())
                        if isinstance(target_mean, torch.Tensor)
                        else None
                    ),
                    "target_std": (
                        float(target_std.detach().cpu().item())
                        if isinstance(target_std, torch.Tensor)
                        else None
                    ),
                },
                output_path,
            )

    print("Training complete.")


if __name__ == "__main__":
    main()
