# train_unified.py 

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset

from collator import CollatorConfig, PretrainingCollator
from dataset import StreamingSequenceDataset
from evolution_transforms import EvolutionTransform, EvolutionTransformConfig
from motif_transforms import MotifTransform, MotifTransformConfig
from mutation_transforms import MutationTransform, MutationTransformConfig
from structure_transforms import StructureTransform, StructureTransformConfig
from task_transforms import PretrainingTransform, PretrainingTransformConfig
from tokenizer import NucleotideTokenizer, TokenizerConfig
from unified_pretraining_model import UnifiedLossConfig, UnifiedPretrainingModel

IGNORE_INDEX = -100


# SEED

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 🔴 FIXED LOSS CONFIG

def build_stage_loss_config(stage: dict[str, Any]) -> UnifiedLossConfig:
    mode = stage["mode"]

    if mode == "foundation":
        return UnifiedLossConfig(
            mlm_weight=1.0,
            foundation_contrastive_weight=0.2,
        )

    elif mode == "motif":
        return UnifiedLossConfig(
            mlm_weight=0.3,
            motif_weight=1.0,
        )

    elif mode == "structure":
        return UnifiedLossConfig(
            structure_weight=1.0,
            structure_pairing_weight=0.5,
            contact_map_weight=0.5,
        )

    elif mode == "evolution":
        return UnifiedLossConfig(
            conservation_weight=1.0,
            gap_rate_weight=0.35,
            covariation_weight=0.5,
        )

    # 🔴 CRITICAL FIX: mutation loss now ACTIVE
    elif mode == "mutation":
        return UnifiedLossConfig(
            wt_mut_contrastive_weight=1.0,      # 🔥 drives learning
            mutation_consistency_weight=0.5,    # 🔥 stabilizes
        )

    return UnifiedLossConfig()


# DATASET WRAPPER

class TransformedIterableDataset(IterableDataset):
    def __init__(self, base, transform):
        super().__init__()
        self.base = base
        self.transform = transform

    def __iter__(self):
        for sample in self.base:
            out = self.transform(sample)
            if out is not None:
                yield out


def build_dataset(stage: dict[str, Any], tokenizer, seed: int):
    return StreamingSequenceDataset(
        files=stage["files"],
        tokenizer=tokenizer,
        file_format=stage.get("file_format", "fasta"),
        window_size=stage.get("context_length"),
        stride=stage.get("stride"),
        min_length=stage.get("min_length", 1),
        max_length=stage.get("max_length"),
        domain_weights=stage.get("domain_weights"),
        family_balancing=stage.get("family_balancing", True),
        length_penalty=stage.get("length_penalty", 0.5),
        motif_upsample_prob=stage.get("motif_upsample_prob", 0.3),
        shuffle_buffer_size=stage.get("shuffle_buffer_size", 1000),
        seed=seed,
    )


# TRANSFORMS

def build_pretraining_config(stage):
    return PretrainingTransformConfig(
        enable_mlm=stage["mode"] == "foundation",
        mlm_strength=stage.get("mlm_strength", 1.0),
        contrastive_strength=stage.get("contrastive_strength", 1.0),
    )


def build_transform(stage, tokenizer, seed):
    base = PretrainingTransform(
        tokenizer,
        build_pretraining_config(stage),
        seed=seed,
    )

    mode = stage["mode"]

    if mode == "foundation":
        return base

    if mode == "motif":
        return lambda s: {
            **base(s),
            **MotifTransform(
                tokenizer,
                MotifTransformConfig(
                    expand_motif_by=stage.get("expand_motif_by", 2),
                    label_dropout_prob=stage.get("motif_label_dropout_prob", 0.2),
                ),
                seed=seed,
            )(s),
        }

    if mode == "structure":
        return lambda s: {
            **base(s),
            **StructureTransform(
                tokenizer,
                StructureTransformConfig(
                    label_dropout_prob=stage.get("structure_label_dropout_prob", 0.2),
                    attention_bias_strength=stage.get("attention_bias_strength", 1.0),
                ),
                seed=seed,
            )(s),
        }

    if mode == "evolution":
        return lambda s: {
            **base(s),
            **EvolutionTransform(
                tokenizer,
                EvolutionTransformConfig(),
            )(s),
        }

    if mode == "mutation":
        return lambda s: {
            **base(s),
            **MutationTransform(
                tokenizer,
                MutationTransformConfig(),
            )(s),
        }

    raise ValueError(f"Unknown mode: {mode}")


# FREEZING

def apply_freezing(model, stage):
    if stage.get("freeze_encoder"):
        model.encoder.freeze_all()
    elif stage.get("freeze_partial"):
        model.encoder.freeze_embedding()
        model.encoder.freeze_transformer(
            n_layers=stage.get("freeze_layers", 4)
        )
    else:
        model.encoder.unfreeze_all()


# TRAIN STAGE

def train_stage(
    model,
    stage,
    tokenizer,
    device,
    optimizer,
    scaler,
    seed,
):
    print(f"\n Stage: {stage['name']} ({stage['mode']})")

    loss_cfg = build_stage_loss_config(stage)

    apply_freezing(model, stage)

    dataset = build_dataset(stage, tokenizer, seed)
    transform = build_transform(stage, tokenizer, seed)

    dataset = TransformedIterableDataset(dataset, transform)

    loader = DataLoader(
        dataset,
        batch_size=stage["batch_size"],
        collate_fn=PretrainingCollator(tokenizer, CollatorConfig()),
    )

    model.train()
    step = 0
    start = time.time()

    for batch in loader:
        if step >= stage["num_steps"]:
            break

        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(batch)
            loss, logs = model.compute_loss(outputs, batch, loss_cfg)

        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at stage={stage['name']} step={step + 1}")
            continue

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        step += 1

        if step % 50 == 0:
            print(f"[{stage['name']}] step={step} loss={float(loss.detach().cpu()):.4f}")

    print(f" Finished {stage['name']} in {time.time() - start:.2f}s")


# MAIN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curriculum", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device)

    tokenizer = NucleotideTokenizer(TokenizerConfig())
    model = UnifiedPretrainingModel(tokenizer).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    with open(args.curriculum, "r", encoding="utf-8") as f:
        stages = json.load(f)

    for stage in stages:
        train_stage(
            model,
            stage,
            tokenizer,
            device,
            optimizer,
            scaler,
            args.seed,
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)

    print(" Training complete")


if __name__ == "__main__":
    main()