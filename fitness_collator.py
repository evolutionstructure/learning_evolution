# fitness_collator.py

from __future__ import annotations

from typing import Any

import torch


# HELPERS

def _pad_1d_long(seqs: list[torch.Tensor], pad_value: int) -> torch.Tensor:
    if not seqs:
        raise ValueError("Cannot pad an empty sequence list.")

    max_len = max(int(x.numel()) for x in seqs)
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long)

    for i, x in enumerate(seqs):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.long)

        if x.ndim != 1:
            raise ValueError(f"Expected 1D tensor, got shape {tuple(x.shape)}")

        out[i, : x.numel()] = x.long()

    return out


def _build_attention_mask(seqs: list[torch.Tensor]) -> torch.Tensor:
    if not seqs:
        raise ValueError("Cannot build masks for an empty sequence list.")

    max_len = max(int(x.numel()) for x in seqs)
    out = torch.zeros((len(seqs), max_len), dtype=torch.bool)

    for i, x in enumerate(seqs):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.long)

        if x.ndim != 1:
            raise ValueError(f"Expected 1D tensor, got shape {tuple(x.shape)}")

        out[i, : x.numel()] = True

    return out


def _stack_optional_features(batch: list[dict[str, Any]]) -> torch.Tensor | None:
    has_any = any("extra_features" in x and x["extra_features"] is not None for x in batch)
    if not has_any:
        return None

    feats: list[torch.Tensor] = []
    feature_dim: int | None = None

    for i, x in enumerate(batch):
        if "extra_features" not in x or x["extra_features"] is None:
            raise KeyError(
                "Inconsistent batch: some samples have extra_features and some do not."
            )

        t = x["extra_features"]
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.float32)

        if t.ndim != 1:
            raise ValueError(
                f"extra_features must be 1D per sample, got shape {tuple(t.shape)} at index {i}"
            )

        if feature_dim is None:
            feature_dim = int(t.numel())
        elif int(t.numel()) != feature_dim:
            raise ValueError(
                f"Inconsistent extra_features dim in batch: expected {feature_dim}, got {int(t.numel())}"
            )

        feats.append(t.float())

    return torch.stack(feats, dim=0)


def _collect_metadata(batch: list[dict[str, Any]], keys: list[str]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for key in keys:
        if any(key in x for x in batch):
            out[key] = [x.get(key) for x in batch]
    return out


def _stack_targets(batch: list[dict[str, Any]]) -> torch.Tensor:
    missing = [i for i, x in enumerate(batch) if "target" not in x]
    if missing:
        raise KeyError(
            f"Batch is missing required key 'target' for sample indices: {missing[:10]}"
            + (" ..." if len(missing) > 10 else "")
        )

    targets: list[torch.Tensor] = []
    for i, x in enumerate(batch):
        t = x["target"]
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.float32)

        if t.ndim == 0:
            t = t.reshape(1)
        elif t.ndim != 1 or t.numel() != 1:
            raise ValueError(
                f"Each target must be a scalar or shape [1], got shape {tuple(t.shape)} at index {i}"
            )

        targets.append(t.float().reshape(()))

    return torch.stack(targets).float()


# COLLATOR

def fitness_collate_fn(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    """
    Handles:
    - WT/MUT pairs
    - single sequences

    Returns a consistent batch dict with:
    - token ids
    - attention masks
    - target
    - generation
    - optional extra_features
    - metadata passthrough

    Contract:
    - Expects dataset samples to provide "target"
    - Preserves original row metadata such as raw fitness where available
    """
    if not batch:
        raise ValueError("Received empty batch.")

    is_pair = "wt_input_ids" in batch[0]

    metadata_keys = [
        "family",
        "domain",
        "source",
        "id",
        "type",
    ]

    
    # PAIR MODE

    if is_pair:
        wt_ids = [x["wt_input_ids"] for x in batch]
        mut_ids = [x["mut_input_ids"] for x in batch]

        wt_input_ids = _pad_1d_long(wt_ids, pad_token_id)
        mut_input_ids = _pad_1d_long(mut_ids, pad_token_id)

        out: dict[str, Any] = {
            "wt_input_ids": wt_input_ids,
            "wt_attention_mask": _build_attention_mask(wt_ids),
            "mut_input_ids": mut_input_ids,
            "mut_attention_mask": _build_attention_mask(mut_ids),
            "target": _stack_targets(batch),
            "generation": torch.tensor(
                [int(x.get("generation", -1)) for x in batch],
                dtype=torch.long,
            ),
        }

        extra_features = _stack_optional_features(batch)
        if extra_features is not None:
            out["extra_features"] = extra_features

        out.update(_collect_metadata(batch, metadata_keys))
        return out


    # SINGLE MODE
    
    input_ids_list = [x["input_ids"] for x in batch]

    out = {
        "input_ids": _pad_1d_long(input_ids_list, pad_token_id),
        "attention_mask": _build_attention_mask(input_ids_list),
        "target": _stack_targets(batch),
        "generation": torch.tensor(
            [int(x.get("generation", -1)) for x in batch],
            dtype=torch.long,
        ),
    }

    extra_features = _stack_optional_features(batch)
    if extra_features is not None:
        out["extra_features"] = extra_features

    out.update(_collect_metadata(batch, metadata_keys))
    return out