# fitness_dataset.py

from __future__ import annotations
from dataclasses import dataclass


import json
import math
from typing import Any

import torch
from torch.utils.data import Dataset



# HELPERS


def normalize_sequence(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().upper()
    if s.lower() == "nan":
        return ""
    return "".join(s.split())


def as_float_or_none(x: Any):
    if x is None:
        return None
    try:
        y = float(x)
    except Exception:
        return None
    if not math.isfinite(y):
        return None
    return float(y)


def load_jsonl(path: str):
    rows = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# DATASET

class FitnessDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        *,
        normalize_targets: bool = True,
        use_delta: bool = True,  
    ):
        self.tokenizer = tokenizer
        self.normalize_targets = normalize_targets
        self.use_delta = use_delta

        raw_rows = load_jsonl(jsonl_path)

        cleaned = []

        for i, row in enumerate(raw_rows):
            seq = normalize_sequence(row.get("sequence", ""))
            if not seq:
                continue

            fitness = as_float_or_none(row.get("fitness"))
            if fitness is None:
                continue

            generation = row.get("generation", -1)

            cleaned.append({
                "sequence": seq,
                "fitness": fitness,
                "generation": int(generation) if generation is not None else -1,
                "id": row.get("id", f"row_{i}"),
            })

        if not cleaned:
            raise ValueError("No valid data.")

        self.rows = cleaned

    
        # GENERATION MEAN
        
        self.gen_to_values = {}

        for r in self.rows:
            g = r["generation"]
            self.gen_to_values.setdefault(g, []).append(r["fitness"])

        self.gen_mean = {
            g: float(sum(vals) / len(vals))
            for g, vals in self.gen_to_values.items()
        }

        
        # TARGET PREP
        
        targets = []

        for r in self.rows:
            if self.use_delta:
                mean = self.gen_mean[r["generation"]]
                delta = r["fitness"] - mean
                r["target"] = delta
            else:
                r["target"] = r["fitness"]

            targets.append(r["target"])

    
        # NORMALIZATION 
    
        if self.normalize_targets:
            t = torch.tensor(targets, dtype=torch.float32)
            self.mean = t.mean()
            self.std = t.std().clamp_min(1e-6)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]

        input_ids = self.tokenizer.encode_to_tensor(r["sequence"])

        target = r["target"]

        if self.normalize_targets and self.mean is not None:
            target = (target - self.mean.item()) / self.std.item()

        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),

            # KEY OUTPUT
            "target": torch.tensor(target, dtype=torch.float32),

            # metadata (useful for ranking/grouping)
            "generation": r["generation"],
            "id": r["id"],
        }
# -------------------------------------------------------------------
# Compatibility helpers for newer evaluation / prediction scripts
# -------------------------------------------------------------------

@dataclass(frozen=True)
class EvolutionFeatureConfig:
    """
    Lightweight compatibility config used by:
      - predict_future_generations.py
      - evaluate_blinded_fitness.py
      - evaluate_blinded_fitness_spreadsheet.py

    This implementation is intentionally conservative and backward-compatible.
    If no evolution annotation is present, the produced feature vector is all zeros.
    """
    constrained_threshold: float = 0.80
    include_presence_flags: bool = True


def _truncate_evolution(evolution: Any, max_length: int | None) -> Any:
    """
    Truncate sequence-aligned evolution fields to max_length.
    Unknown / unstructured fields are passed through unchanged.
    """
    if evolution is None or max_length is None:
        return evolution

    if not isinstance(evolution, dict):
        return evolution

    out = dict(evolution)

    for key in [
        "conservation",
        "gap_rates",
        "gap_rate",
        "is_constrained",
        "presence_mask",
    ]:
        if key in out and isinstance(out[key], list):
            out[key] = out[key][:max_length]

    if "covariation_pairs" in out and isinstance(out["covariation_pairs"], list):
        kept = []
        for item in out["covariation_pairs"]:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    i, j = int(item[0]), int(item[1])
                except Exception:
                    continue
                if 0 <= i < max_length and 0 <= j < max_length:
                    kept.append([i, j])
        out["covariation_pairs"] = kept

    return out


def _validate_evolution(seq: str, evolution: Any, field_name: str = "evolution") -> Any:
    """
    Lightweight validator. Keeps the evaluator robust without requiring the
    full richer evolution pipeline. Returns normalized dict or raises on gross
    type mismatches only.
    """
    if evolution is None:
        return None

    if not isinstance(evolution, dict):
        raise ValueError(f"{field_name} must be a dict or None, got {type(evolution).__name__}")

    seq_len = len(seq)
    out = dict(evolution)

    for key in ["conservation", "gap_rates", "gap_rate", "is_constrained", "presence_mask"]:
        if key in out and out[key] is not None:
            if not isinstance(out[key], list):
                raise ValueError(f"{field_name}['{key}'] must be a list if present")
            # allow shorter/longer lists but clip to sequence length for robustness
            out[key] = list(out[key])[:seq_len]

    if "covariation_pairs" in out and out["covariation_pairs"] is not None:
        if not isinstance(out["covariation_pairs"], list):
            raise ValueError(f"{field_name}['covariation_pairs'] must be a list if present")
        pairs = []
        for item in out["covariation_pairs"]:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            try:
                i, j = int(item[0]), int(item[1])
            except Exception:
                continue
            if 0 <= i < seq_len and 0 <= j < seq_len and i != j:
                pairs.append([i, j])
        out["covariation_pairs"] = pairs

    return out


def _mean_or_zero(values: list[float]) -> float:
    vals = []
    for x in values:
        try:
            xf = float(x)
        except Exception:
            continue
        if math.isfinite(xf):
            vals.append(xf)
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def _fraction_true(values: list[Any], threshold: float = 0.5) -> float:
    if not values:
        return 0.0
    good = 0
    total = 0
    for x in values:
        try:
            xf = float(x)
        except Exception:
            continue
        if math.isfinite(xf):
            total += 1
            if xf >= threshold:
                good += 1
    if total == 0:
        return 0.0
    return float(good / total)


def _single_sequence_evolution_features(
    seq: str,
    evolution: Any,
    config: EvolutionFeatureConfig,
) -> list[float]:
    """
    Backward-compatible engineered features for one sequence.

    Current feature layout:
      0. mean_conservation
      1. mean_gap_rate
      2. constrained_fraction
      3. covariation_pair_density
      4. has_evolution               (optional presence flag)
      5. has_covariation_pairs       (optional presence flag)
      6. has_conservation_signal     (optional presence flag)
    """
    seq_len = max(1, len(seq))

    if evolution is None or not isinstance(evolution, dict):
        base = [0.0, 0.0, 0.0, 0.0]
        if config.include_presence_flags:
            base.extend([0.0, 0.0, 0.0])
        return base

    conservation = evolution.get("conservation", [])
    if not isinstance(conservation, list):
        conservation = []

    gap_rates = evolution.get("gap_rates", evolution.get("gap_rate", []))
    if not isinstance(gap_rates, list):
        gap_rates = []

    is_constrained = evolution.get("is_constrained", [])
    if not isinstance(is_constrained, list):
        is_constrained = []

    covariation_pairs = evolution.get("covariation_pairs", [])
    if not isinstance(covariation_pairs, list):
        covariation_pairs = []

    mean_conservation = _mean_or_zero(conservation)
    mean_gap_rate = _mean_or_zero(gap_rates)

    if is_constrained:
        constrained_fraction = _fraction_true(is_constrained, threshold=config.constrained_threshold)
    else:
        constrained_fraction = 0.0

    valid_pair_count = 0
    for item in covariation_pairs:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                i, j = int(item[0]), int(item[1])
            except Exception:
                continue
            if 0 <= i < seq_len and 0 <= j < seq_len and i != j:
                valid_pair_count += 1

    covariation_pair_density = float(valid_pair_count / seq_len)

    feats = [
        mean_conservation,
        mean_gap_rate,
        constrained_fraction,
        covariation_pair_density,
    ]

    if config.include_presence_flags:
        feats.extend([
            1.0,  # has_evolution
            1.0 if valid_pair_count > 0 else 0.0,
            1.0 if len(conservation) > 0 else 0.0,
        ])

    return feats


def infer_extra_feature_dim(config: EvolutionFeatureConfig) -> int:
    return 7 if config.include_presence_flags else 4
