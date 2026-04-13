# fitness_checkpoint_utils.py


from __future__ import annotations

from typing import Any

import torch


def _extract_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise TypeError(
            f"Unsupported checkpoint type: {type(ckpt).__name__}. "
            "Expected a dict or a checkpoint containing 'model_state_dict'."
        )

    if not isinstance(state, dict):
        raise TypeError(
            f"Checkpoint state must be a dict, got {type(state).__name__}"
        )

    return state


def _strip_prefix_from_state_dict(
    state: dict[str, torch.Tensor],
    prefix: str,
) -> dict[str, torch.Tensor]:
    plen = len(prefix)
    return {
        k[plen:]: v
        for k, v in state.items()
        if k.startswith(prefix)
    }


def _filter_exact_module_keys(
    state: dict[str, torch.Tensor],
    module: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """
    Fallback: keep only keys that exactly match the target module state_dict keys.
    """
    target_keys = set(module.state_dict().keys())
    return {
        k: v
        for k, v in state.items()
        if k in target_keys
    }


def load_pretrained_encoder_into_fitness_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: str = "cpu",
) -> None:
    """
    Loads pretrained encoder weights into a target module.

    Typical usage:
        load_pretrained_encoder_into_fitness_model(model.encoder, "step_50.pt")

    Supported checkpoint styles:
      1. Full unified-pretraining checkpoint with keys like:
            encoder.embedding.token_embeddings.weight
      2. Encoder-only checkpoint with keys like:
            embedding.token_embeddings.weight
      3. Generic checkpoint with model_state_dict or raw state_dict

    Behavior:
      - If checkpoint contains 'encoder.'-prefixed keys and you pass model.encoder,
        the prefix is stripped automatically.
      - strict=False is used so downstream-specific heads can remain randomly initialized.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = _extract_state_dict(ckpt)

    target_keys = set(model.state_dict().keys())

    # Case 1: checkpoint is a full unified model with encoder.* keys
    has_encoder_prefix = any(k.startswith("encoder.") for k in state.keys())
    if has_encoder_prefix:
        encoder_state = _strip_prefix_from_state_dict(state, "encoder.")
        if encoder_state:
            state_to_load = encoder_state
        else:
            state_to_load = {}
    else:
        state_to_load = state

    # Case 2: if still mismatched, keep only keys that directly match target module
    overlap = target_keys.intersection(state_to_load.keys())
    if not overlap:
        state_to_load = _filter_exact_module_keys(state_to_load, model)

    if not state_to_load:
        raise RuntimeError(
            "No compatible checkpoint keys found for target module. "
            "This usually means you passed the wrong checkpoint or wrong module."
        )

    missing, unexpected = model.load_state_dict(state_to_load, strict=False)

    loaded_keys = set(state_to_load.keys())
    matched_keys = loaded_keys.intersection(target_keys)

    print("Loaded checkpoint with strict=False")
    print(f"Checkpoint path: {checkpoint_path}")
    print(f"Target module: {type(model).__name__}")
    print(f"Loaded parameter keys: {len(matched_keys)} / {len(target_keys)}")

    print("Missing keys:", missing[:10], "..." if len(missing) > 10 else "")
    print("Unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")