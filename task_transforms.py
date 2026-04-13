# task_transforms.py 

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional

import torch


# CONFIG

@dataclass(frozen=True)
class SpanMaskingConfig:
    mask_prob: float = 0.15
    min_span_len: int = 1
    max_span_len: int = 6


@dataclass(frozen=True)
class ContrastiveViewConfig:
    enabled: bool = True
    make_two_views: bool = True

    reverse_complement_prob: float = 0.5
    crop_min_frac: float = 0.6
    crop_max_frac: float = 1.0

    jitter_prob: float = 0.3
    jitter_strength: int = 2

    # curriculum scaling
    strength: float = 1.0


@dataclass(frozen=True)
class PretrainingTransformConfig:
    span: SpanMaskingConfig = SpanMaskingConfig()
    contrastive: ContrastiveViewConfig = ContrastiveViewConfig()

    # 🔥 curriculum knobs
    enable_mlm: bool = True
    mlm_strength: float = 1.0   # scales mask_prob
    contrastive_strength: float = 1.0


IGNORE_INDEX = -100


# HELPERS

def random_span_mask(seq_len, cfg, rng):
    mask = torch.zeros(seq_len, dtype=torch.bool)

    i = 0
    while i < seq_len:
        if rng.random() < cfg.mask_prob:
            span = rng.randint(cfg.min_span_len, cfg.max_span_len)
            end = min(seq_len, i + span)
            mask[i:end] = True
            i = end
        else:
            i += 1

    if not mask.any() and seq_len > 0:
        mask[rng.randint(0, seq_len - 1)] = True

    return mask


def apply_mlm(input_ids, mask, tokenizer):
    labels = input_ids.clone()
    labels[~mask] = IGNORE_INDEX

    output_ids = input_ids.clone()

    rand = torch.rand_like(output_ids.float())

    masked = mask & (rand < 0.8)
    random_tok = mask & (rand >= 0.8) & (rand < 0.9)

    output_ids[masked] = tokenizer.mask_token_id

    if random_tok.any():
        vocab = list(range(tokenizer.vocab_size))
        for idx in torch.where(random_tok)[0]:
            output_ids[idx] = random.choice(vocab)

    return output_ids, labels


def reverse_complement(seq: str):
    comp = {"A": "T", "T": "A", "U": "A", "C": "G", "G": "C"}
    return "".join(comp.get(x, x) for x in reversed(seq))


#  TRANSFORM

class PretrainingTransform:
    def __init__(self, tokenizer, config: PretrainingTransformConfig, seed=42):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def __call__(self, sample: dict):
        seq = sample.get("sequence")
        if not seq:
            return None

        input_ids = self.tokenizer.encode_to_tensor(seq)

        
        #  MLM (CURRICULUM CONTROLLED)

        if self.cfg.enable_mlm and self.cfg.mlm_strength > 0:
            scaled_prob = self.cfg.span.mask_prob * self.cfg.mlm_strength

            span_cfg = SpanMaskingConfig(
                mask_prob=scaled_prob,
                min_span_len=self.cfg.span.min_span_len,
                max_span_len=self.cfg.span.max_span_len,
            )

            mask = random_span_mask(len(input_ids), span_cfg, self.rng)
            corrupted, labels = apply_mlm(input_ids, mask, self.tokenizer)

        else:
            corrupted = input_ids
            labels = torch.full_like(input_ids, IGNORE_INDEX)


        #  CONTRASTIVE (WEAKEN OVER TIME)
    
        contrastive_enabled = (
            self.cfg.contrastive.enabled
            and self.cfg.contrastive_strength > 0
        )

        if contrastive_enabled:
            seq2 = seq

            if self.rng.random() < self.cfg.contrastive.reverse_complement_prob * self.cfg.contrastive_strength:
                seq2 = reverse_complement(seq2)

            # crop
            L = len(seq2)
            frac = self.rng.uniform(
                self.cfg.contrastive.crop_min_frac,
                self.cfg.contrastive.crop_max_frac,
            )
            new_L = max(1, int(L * frac))
            start = self.rng.randint(0, max(0, L - new_L))
            seq2 = seq2[start:start + new_L]

            input_ids_2 = self.tokenizer.encode_to_tensor(seq2)

        else:
            input_ids_2 = None

        
        # OUTPUT
    
        out = {
            "input_ids": corrupted,
            "attention_mask": torch.ones_like(corrupted, dtype=torch.bool),
            "mlm_labels": labels,
        }

        if input_ids_2 is not None:
            out["input_ids_2"] = input_ids_2
            out["attention_mask_2"] = torch.ones_like(input_ids_2, dtype=torch.bool)

        return out