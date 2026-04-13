# structure_transforms.py 

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch


# CONFIG

@dataclass(frozen=True)
class StructureTransformConfig:
    use_structure_labels: bool = True
    use_pairing_labels: bool = True
    use_contact_map: bool = True
    use_structure_attention_bias: bool = True

    # curriculum scaling
    label_dropout_prob: float = 0.2
    attention_bias_strength: float = 1.0

    # contact control
    max_contact_distance: int = 512
    subsample_pairs: bool = True
    pair_subsample_prob: float = 0.3

    # metadata passthrough
    passthrough_keys: tuple[str, ...] = (
        "id",
        "header",
        "family",
        "domain",
        "source",
        "generation",
    )


IGNORE = -100


# HELPERS

def _special_token_ids(tokenizer) -> set[int]:
    ids = {
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "bos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    }
    return {int(x) for x in ids if x is not None}


def _content_positions(input_ids: torch.Tensor, tokenizer) -> list[int]:
    special = _special_token_ids(tokenizer)
    return [i for i, tok in enumerate(input_ids.tolist()) if int(tok) not in special]


def _validate_1d_length(values: list[Any], expected: int, name: str) -> None:
    if len(values) != expected:
        raise ValueError(
            f"Structure field '{name}' length mismatch: expected {expected}, got {len(values)}"
        )


def _token_aligned_long_labels(
    token_len: int,
    content_positions: list[int],
    raw_values: list[int],
    *,
    ignore_index: int = IGNORE,
) -> torch.Tensor:
    out = torch.full((token_len,), ignore_index, dtype=torch.long)
    for pos, value in zip(content_positions, raw_values):
        out[pos] = int(value)
    return out


def apply_label_dropout(
    labels: torch.Tensor,
    p: float,
    rng: random.Random,
    *,
    ignore_index: int = IGNORE,
) -> torch.Tensor:
    if p <= 0:
        return labels

    out = labels.clone()
    valid_idx = torch.nonzero(out != ignore_index, as_tuple=False).reshape(-1)

    if valid_idx.numel() == 0:
        return out

    for idx in valid_idx.tolist():
        if rng.random() < p:
            out[idx] = ignore_index

    return out


def build_pairing_labels(
    token_len: int,
    content_positions: list[int],
    pairs_raw: list[tuple[int, int]],
) -> torch.Tensor:
    labels = torch.full((token_len,), IGNORE, dtype=torch.long)

    # all content tokens start as unpaired
    for pos in content_positions:
        labels[pos] = 0

    # paired positions become 1
    for raw_i, raw_j in pairs_raw:
        tok_i = content_positions[raw_i]
        tok_j = content_positions[raw_j]
        labels[tok_i] = 1
        labels[tok_j] = 1

    return labels


def build_empty_contact_map(
    token_len: int,
    content_positions: list[int],
) -> torch.Tensor:
    """
    Batch-stable default:
    - IGNORE everywhere
    - 0 on valid content-content cells
    """
    mat = torch.full((token_len, token_len), IGNORE, dtype=torch.long)
    for pi in content_positions:
        for pj in content_positions:
            mat[pi, pj] = 0
    return mat


def build_contact_map(
    token_len: int,
    content_positions: list[int],
    pairs_raw: list[tuple[int, int]],
    cfg: StructureTransformConfig,
    rng: random.Random,
) -> torch.Tensor:
    mat = build_empty_contact_map(token_len, content_positions)

    if not content_positions:
        return mat

    selected_pairs = pairs_raw
    if cfg.subsample_pairs and selected_pairs:
        selected_pairs = [
            p for p in selected_pairs
            if rng.random() < cfg.pair_subsample_prob
        ]

    for raw_i, raw_j in selected_pairs:
        tok_i = content_positions[raw_i]
        tok_j = content_positions[raw_j]

        if abs(tok_i - tok_j) > cfg.max_contact_distance:
            continue

        mat[tok_i, tok_j] = 1
        mat[tok_j, tok_i] = 1

    return mat


def build_empty_attention_bias(token_len: int) -> torch.Tensor:
    return torch.zeros((token_len, token_len), dtype=torch.float32)


def build_attention_bias(
    token_len: int,
    content_positions: list[int],
    pairs_raw: list[tuple[int, int]],
    cfg: StructureTransformConfig,
) -> torch.Tensor:
    bias = build_empty_attention_bias(token_len)

    for raw_i, raw_j in pairs_raw:
        tok_i = content_positions[raw_i]
        tok_j = content_positions[raw_j]

        if abs(tok_i - tok_j) > cfg.max_contact_distance:
            continue

        bias[tok_i, tok_j] = float(cfg.attention_bias_strength)
        bias[tok_j, tok_i] = float(cfg.attention_bias_strength)

    return bias


def _normalize_pairs(
    pairs: Any,
    raw_length: int,
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if pairs is None:
        return out

    if not isinstance(pairs, list):
        raise ValueError("structure pairs must be a list")

    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue

        i, j = item
        try:
            i = int(i)
            j = int(j)
        except Exception:
            continue

        if i < 0 or j < 0 or i >= raw_length or j >= raw_length or i == j:
            continue

        if j < i:
            i, j = j, i

        out.append((i, j))

    return sorted(set(out))


def _resolve_structure_dict(sample: dict[str, Any]) -> dict[str, Any] | None:
    """
    Supports:
      1) nested schema:
         sample["structure"] = {...}
      2) flat schema:
         sample has structure fields at top level
      3) dataset-specific schema:
         sample["structure_pairs"]
    """
    structure = sample.get("structure")
    if structure is not None:
        if not isinstance(structure, dict):
            raise TypeError(
                f"sample['structure'] must be dict, got {type(structure).__name__}"
            )
        return structure

    flat_keys = (
        "labels",
        "pairs",
        "structure_labels",
        "structure_pairs",
        "dot_bracket",
    )
    if any(k in sample for k in flat_keys):
        return sample

    return None


def _extract_raw_labels(structure: dict[str, Any]) -> list[int] | None:
    if "labels" in structure:
        return structure["labels"]
    if "structure_labels" in structure:
        return structure["structure_labels"]
    return None


def _extract_raw_pairs(structure: dict[str, Any]) -> Any:
    if "pairs" in structure:
        return structure["pairs"]
    if "structure_pairs" in structure:
        return structure["structure_pairs"]
    return []



# TRANSFORM

class StructureTransform:
    """
    Supported input schemas:

    Nested:
    {
        "input_ids": Tensor[Ltok],
        "structure": {
            "labels": List[int],
            "pairs": List[[i, j]]
        }
    }

    Flat:
    {
        "input_ids": Tensor[Ltok],
        "labels": List[int],
        "pairs": List[[i, j]]
    }

    Dataset-specific:
    {
        "input_ids": Tensor[Ltok],
        "structure_pairs": List[[i, j]]
    }

    Output keys:
      - input_ids
      - attention_mask
      - structure_labels         [Ltok] long, optional
      - pairing_labels           [Ltok] long
      - contact_map_labels       [Ltok,Ltok] long
      - structure_attention_bias [Ltok,Ltok] float

    Batch-stability rule:
      If structure mode is enabled and structure data is present, this transform
      emits pairing/contact/bias tensors even when the current window has zero pairs.
    """

    def __init__(
        self,
        tokenizer,
        config: StructureTransformConfig = StructureTransformConfig(),
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "input_ids" not in sample:
            raise KeyError("StructureTransform requires sample['input_ids'].")

        input_ids = sample["input_ids"]
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1:
            raise ValueError(
                f"StructureTransform expects 1D torch.Tensor input_ids, got {type(input_ids).__name__}"
            )

        token_len = int(input_ids.numel())
        content_positions = _content_positions(input_ids, self.tokenizer)
        raw_len = len(content_positions)

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        }

        structure = _resolve_structure_dict(sample)
        if structure is None:
            for k in self.cfg.passthrough_keys:
                if k in sample:
                    out[k] = sample[k]
            return out

        
        # STRUCTURE LABELS 

        if self.cfg.use_structure_labels:
            labels_raw = _extract_raw_labels(structure)
            if labels_raw is not None:
                _validate_1d_length(labels_raw, raw_len, "labels")
                labels = _token_aligned_long_labels(
                    token_len,
                    content_positions,
                    [int(x) for x in labels_raw],
                    ignore_index=IGNORE,
                )
                labels = apply_label_dropout(
                    labels,
                    self.cfg.label_dropout_prob,
                    self.rng,
                    ignore_index=IGNORE,
                )
                out["structure_labels"] = labels

        
        # PAIRS
        
        pairs_raw = _normalize_pairs(
            _extract_raw_pairs(structure),
            raw_length=raw_len,
        )

        
        # PAIRING LABELS (always emit if enabled)
    
        if self.cfg.use_pairing_labels:
            pairing = build_pairing_labels(
                token_len,
                content_positions,
                pairs_raw,
            )
            pairing = apply_label_dropout(
                pairing,
                self.cfg.label_dropout_prob,
                self.rng,
                ignore_index=IGNORE,
            )
            out["pairing_labels"] = pairing


        # CONTACT MAP (always emit if enabled)

        if self.cfg.use_contact_map:
            contact = build_contact_map(
                token_len,
                content_positions,
                pairs_raw,
                self.cfg,
                self.rng,
            )
            out["contact_map_labels"] = contact


        # ATTENTION BIAS (always emit if enabled)
        
        if self.cfg.use_structure_attention_bias:
            bias = build_attention_bias(
                token_len,
                content_positions,
                pairs_raw,
                self.cfg,
            )
            out["structure_attention_bias"] = bias

        
        # METADATA PASSTHROUGH
    
        for k in self.cfg.passthrough_keys:
            if k in sample:
                out[k] = sample[k]

        return out