# motif_transforms.py 

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

import torch


# CONFIG

@dataclass(frozen=True)
class MotifTransformConfig:
    enabled: bool = True

    # motif expansion (context)
    expand_motif_by: int = 0

    # curriculum / noise controls
    label_dropout_prob: float = 0.2
    dense_negative_labels: bool = False
    motif_weight_scale: float = 1.0  # reserved for future use
    negative_subsample_prob: float = 0.2


IGNORE = -100



# HELPERS

def apply_label_dropout(
    labels: torch.Tensor,
    p: float,
    rng: random.Random,
) -> torch.Tensor:
    """
    Replaces a fraction of currently supervised positions with IGNORE.
    Uses python RNG for deterministic per-transform behavior.
    """
    if p <= 0:
        return labels

    out = labels.clone()
    valid_idx = torch.nonzero(out != IGNORE, as_tuple=False).reshape(-1)

    if valid_idx.numel() == 0:
        return out

    for idx in valid_idx.tolist():
        if rng.random() < p:
            out[idx] = IGNORE

    return out


def normalize_spans(
    spans: Iterable,
    length: int,
) -> list[tuple[int, int]]:
    """
    Defensive normalization:
    - accepts list/tuple pairs
    - clips to [0, length]
    - drops malformed / empty spans
    - deduplicates
    """
    out: list[tuple[int, int]] = []

    for item in spans:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue

        s, e = item
        try:
            s = int(s)
            e = int(e)
        except Exception:
            continue

        s = max(0, min(s, length))
        e = max(0, min(e, length))

        if e <= s:
            continue

        out.append((s, e))

    return sorted(set(out))


def expand_spans(
    spans: list[tuple[int, int]],
    length: int,
    expand_by: int,
) -> list[tuple[int, int]]:
    if expand_by <= 0:
        return spans

    new_spans: list[tuple[int, int]] = []
    for s, e in spans:
        s2 = max(0, s - expand_by)
        e2 = min(length, e + expand_by)
        if e2 > s2:
            new_spans.append((s2, e2))

    return sorted(set(new_spans))


def build_motif_labels(
    length: int,
    spans: list[tuple[int, int]],
    dense_negatives: bool,
    neg_subsample_prob: float,
    rng: random.Random,
) -> torch.Tensor:
    """
    Output labels:
      1       motif position
      0       supervised negative
      IGNORE  unsupervised / dropped position
    """
    labels = torch.full((length,), IGNORE, dtype=torch.long)
    motif_mask = torch.zeros(length, dtype=torch.bool)

    for s, e in spans:
        motif_mask[s:e] = True

    for i in range(length):
        if motif_mask[i]:
            labels[i] = 1
        else:
            if dense_negatives:
                labels[i] = 0
            else:
                labels[i] = 0 if rng.random() < neg_subsample_prob else IGNORE

    return labels



# TRANSFORM


class MotifTransform:
    """
    Produces a batch-safe motif supervision view.

    Always returns:
      - input_ids
      - attention_mask

    If motif mode is enabled, also always returns:
      - motif_labels

    This guarantees batch schema consistency for the collator.
    """

    def __init__(self, tokenizer, config: MotifTransformConfig, seed: int = 42):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def __call__(self, sample: dict):
        input_ids = sample["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)

        if input_ids.ndim != 1:
            raise ValueError(
                f"MotifTransform expected 1D input_ids, got shape {tuple(input_ids.shape)}"
            )

        L = int(input_ids.numel())

        out = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        }

        if not self.cfg.enabled:
            return out

        raw_spans = sample.get("motif_spans", [])
        spans = normalize_spans(raw_spans, L)

        # IMPORTANT:
        # Even if no motif spans exist, emit IGNORE labels so the collator
        # sees a consistent schema across the whole batch.
        if not spans:
            out["motif_labels"] = torch.full((L,), IGNORE, dtype=torch.long)
            return out

        # Expand motif context if requested
        spans = expand_spans(
            spans,
            L,
            self.cfg.expand_motif_by,
        )

        # Build labels
        labels = build_motif_labels(
            L,
            spans,
            self.cfg.dense_negative_labels,
            self.cfg.negative_subsample_prob,
            self.rng,
        )

        # Curriculum-style supervision dropout
        labels = apply_label_dropout(
            labels,
            self.cfg.label_dropout_prob,
            self.rng,
        )

        out["motif_labels"] = labels
        return out