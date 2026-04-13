# evolution_transforms.py

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch


IGNORE = -100

# CONFIG

@dataclass(frozen=True)
class EvolutionTransformConfig:
    use_conservation: bool = True
    use_gap_rates: bool = True
    use_covariation: bool = True
    use_attention_bias: bool = True

    # token-level supervision dropout
    label_dropout_prob: float = 0.1

    # pair supervision controls
    max_pairs: int = 256
    subsample_pairs: bool = True
    pair_subsample_prob: float = 0.5

    # negative supervision for covariation map
    dense_negative_labels: bool = True
    negative_subsample_prob: float = 0.1

    # metadata passthrough
    passthrough_keys: tuple[str, ...] = (
        "id",
        "header",
        "family",
        "domain",
        "source",
        "generation",
        "msa_depth",
    )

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
            f"Evolution field '{name}' length mismatch: expected {expected}, got {len(values)}"
        )


def _token_aligned_float_labels(
    token_len: int,
    content_positions: list[int],
    raw_values: list[float],
) -> torch.Tensor:
    out = torch.zeros((token_len,), dtype=torch.float32)
    for pos, value in zip(content_positions, raw_values):
        out[pos] = float(value)
    return out


def _token_aligned_valid_mask(
    token_len: int,
    content_positions: list[int],
    raw_mask: list[int] | list[bool] | None,
) -> torch.Tensor:
    out = torch.zeros((token_len,), dtype=torch.bool)

    if raw_mask is None:
        for pos in content_positions:
            out[pos] = True
        return out

    for pos, value in zip(content_positions, raw_mask):
        out[pos] = bool(value)

    return out


def _apply_float_label_dropout(
    values: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    p: float,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    if p <= 0:
        return values, valid_mask

    out_values = values.clone()
    out_mask = valid_mask.clone()

    idx = torch.nonzero(out_mask, as_tuple=False).reshape(-1)
    if idx.numel() == 0:
        return out_values, out_mask

    for flat_i in idx.tolist():
        if rng.random() < p:
            out_mask[flat_i] = False
            out_values[flat_i] = 0.0

    return out_values, out_mask


def _normalize_pairs(
    pairs: Any,
    raw_length: int,
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if pairs is None:
        return out

    if not isinstance(pairs, list):
        raise ValueError("evolution['covariation_pairs'] must be a list")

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


def _build_covariation_labels(
    token_len: int,
    content_positions: list[int],
    pairs_raw: list[tuple[int, int]],
    *,
    cfg: EvolutionTransformConfig,
    rng: random.Random,
) -> torch.Tensor:
    mat = torch.full((token_len, token_len), IGNORE, dtype=torch.long)

    if not content_positions:
        return mat

    if cfg.dense_negative_labels:
        for pi in content_positions:
            for pj in content_positions:
                mat[pi, pj] = 0
    elif cfg.negative_subsample_prob > 0:
        for pi in content_positions:
            for pj in content_positions:
                if rng.random() < cfg.negative_subsample_prob:
                    mat[pi, pj] = 0

    selected_pairs = pairs_raw
    if cfg.subsample_pairs and selected_pairs:
        selected_pairs = [
            p for p in selected_pairs
            if rng.random() < cfg.pair_subsample_prob
        ]

    if cfg.max_pairs > 0:
        selected_pairs = selected_pairs[: cfg.max_pairs]

    for raw_i, raw_j in selected_pairs:
        tok_i = content_positions[raw_i]
        tok_j = content_positions[raw_j]
        mat[tok_i, tok_j] = 1
        mat[tok_j, tok_i] = 1

    return mat


def _build_attention_bias(
    token_len: int,
    content_positions: list[int],
    pairs_raw: list[tuple[int, int]],
) -> torch.Tensor:
    bias = torch.zeros((token_len, token_len), dtype=torch.float32)

    for raw_i, raw_j in pairs_raw:
        tok_i = content_positions[raw_i]
        tok_j = content_positions[raw_j]
        bias[tok_i, tok_j] = 1.0
        bias[tok_j, tok_i] = 1.0

    return bias


def _resolve_evolution_dict(sample: dict[str, Any]) -> dict[str, Any] | None:
    evo = sample.get("evolution")
    if evo is not None:
        if not isinstance(evo, dict):
            raise TypeError(f"sample['evolution'] must be dict, got {type(evo).__name__}")
        return evo

    flat_keys = (
        "conservation_scores",
        "conservation_bins",
        "gap_rates",
        "gap_rate_valid_mask",
        "covariation_pairs",
        "msa_depth",
        "consensus_sequence",
    )
    if any(k in sample for k in flat_keys):
        return sample

    return None


# TRANSFORM


class EvolutionTransform:
    """
    Produces:
      - conservation_labels      [Ltok] float
      - gap_rate_labels          [Ltok] float
      - gap_rate_valid_mask      [Ltok] bool
      - covariation_labels       [Ltok, Ltok] long in {0,1,-100}
      - evolution_attention_bias [Ltok, Ltok] float
    """

    def __init__(
        self,
        tokenizer,
        config: EvolutionTransformConfig = EvolutionTransformConfig(),
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "input_ids" not in sample:
            raise KeyError("EvolutionTransform requires sample['input_ids'].")

        input_ids = sample["input_ids"]
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1:
            raise ValueError(
                f"EvolutionTransform expects 1D torch.Tensor input_ids, got {type(input_ids).__name__}"
            )

        token_len = int(input_ids.numel())
        content_positions = _content_positions(input_ids, self.tokenizer)
        raw_len = len(content_positions)

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        }

        evo = _resolve_evolution_dict(sample)
        if evo is None:
            for k in self.cfg.passthrough_keys:
                if k in sample:
                    out[k] = sample[k]
            return out

        # CONSERVATION (FLOAT regression target)
        # Prefer conservation_scores; fallback to bins cast to float.
        
        if self.cfg.use_conservation:
            cons_values = None

            if "conservation_scores" in evo:
                cons_values = [float(x) for x in evo["conservation_scores"]]
                _validate_1d_length(cons_values, raw_len, "conservation_scores")
            elif "conservation_bins" in evo:
                cons_values = [float(x) for x in evo["conservation_bins"]]
                _validate_1d_length(cons_values, raw_len, "conservation_bins")

            if cons_values is not None:
                labels = _token_aligned_float_labels(
                    token_len,
                    content_positions,
                    cons_values,
                )
                valid_mask = _token_aligned_valid_mask(
                    token_len,
                    content_positions,
                    None,
                )
                labels, valid_mask = _apply_float_label_dropout(
                    labels,
                    valid_mask,
                    p=self.cfg.label_dropout_prob,
                    rng=self.rng,
                )
                out["conservation_labels"] = labels
                out["conservation_valid_mask"] = valid_mask

        
        # GAP RATE REGRESSION
    
        if self.cfg.use_gap_rates and "gap_rates" in evo:
            gap_rates = evo["gap_rates"]
            _validate_1d_length(gap_rates, raw_len, "gap_rates")

            raw_valid_mask = evo.get("gap_rate_valid_mask")
            if raw_valid_mask is not None:
                _validate_1d_length(raw_valid_mask, raw_len, "gap_rate_valid_mask")

            labels = _token_aligned_float_labels(
                token_len,
                content_positions,
                [float(x) for x in gap_rates],
            )
            valid_mask = _token_aligned_valid_mask(
                token_len,
                content_positions,
                raw_valid_mask,
            )

            labels, valid_mask = _apply_float_label_dropout(
                labels,
                valid_mask,
                p=self.cfg.label_dropout_prob,
                rng=self.rng,
            )

            out["gap_rate_labels"] = labels
            out["gap_rate_valid_mask"] = valid_mask


        # COVARIATION

        pairs_raw = _normalize_pairs(
            evo.get("covariation_pairs", []),
            raw_length=raw_len,
        )

        if self.cfg.use_covariation:
            cov_labels = _build_covariation_labels(
                token_len,
                content_positions,
                pairs_raw,
                cfg=self.cfg,
                rng=self.rng,
            )
            out["covariation_labels"] = cov_labels

    
        # ATTENTION BIAS
        if self.cfg.use_attention_bias:
            if pairs_raw:
                bias = _build_attention_bias(
                    token_len,
                    content_positions,
                    pairs_raw,
                )
            else:
                bias = torch.zeros((token_len, token_len), dtype=torch.float32)
            out["evolution_attention_bias"] = bias

    
        # METADATA PASSTHROUGH
        
        for k in self.cfg.passthrough_keys:
            if k in sample:
                out[k] = sample[k]

        for k in ("msa_depth", "consensus_sequence"):
            if k in evo:
                out[k] = evo[k]

        return out