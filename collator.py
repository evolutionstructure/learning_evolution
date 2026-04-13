# collator.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from tokenizer import NucleotideTokenizer


# CONFIG

@dataclass(frozen=True)
class CollatorConfig:
    pad_to_multiple_of: int | None = None

# HELPERS

def _round_up_to_multiple(length: int, multiple: int) -> int:
    if multiple <= 0:
        return length
    remainder = length % multiple
    if remainder == 0:
        return length
    return length + (multiple - remainder)


def _pad_1d_tensors(
    tensors: list[torch.Tensor],
    *,
    pad_value: int | float | bool,
    pad_to_multiple_of: int | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not tensors:
        raise ValueError("Cannot pad an empty tensor list.")

    max_len = max(int(t.numel()) for t in tensors)
    if pad_to_multiple_of is not None:
        max_len = _round_up_to_multiple(max_len, pad_to_multiple_of)

    out_dtype = dtype if dtype is not None else tensors[0].dtype
    out = torch.full(
        (len(tensors), max_len),
        fill_value=pad_value,
        dtype=out_dtype,
    )

    for i, t in enumerate(tensors):
        if t.ndim != 1:
            raise ValueError(
                f"_pad_1d_tensors expects 1D tensors, got shape {tuple(t.shape)}"
            )
        out[i, : t.numel()] = t.to(out_dtype)

    return out


def _pad_2d_square_tensors(
    tensors: list[torch.Tensor],
    *,
    pad_value: int | float,
    pad_to_multiple_of: int | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Pads a list of square [L, L] tensors into [B, M, M].
    """
    if not tensors:
        raise ValueError("Cannot pad an empty tensor list.")

    max_len = 0
    for t in tensors:
        if t.ndim != 2:
            raise ValueError(
                f"_pad_2d_square_tensors expects 2D tensors, got shape {tuple(t.shape)}"
            )
        if t.shape[0] != t.shape[1]:
            raise ValueError(
                f"_pad_2d_square_tensors expects square tensors, got shape {tuple(t.shape)}"
            )
        max_len = max(max_len, int(t.shape[0]))

    if pad_to_multiple_of is not None:
        max_len = _round_up_to_multiple(max_len, pad_to_multiple_of)

    out_dtype = dtype if dtype is not None else tensors[0].dtype
    out = torch.full(
        (len(tensors), max_len, max_len),
        fill_value=pad_value,
        dtype=out_dtype,
    )

    for i, t in enumerate(tensors):
        L = int(t.shape[0])
        out[i, :L, :L] = t.to(out_dtype)

    return out


def _is_string_list(values: list[Any]) -> bool:
    return all(isinstance(v, str) for v in values)


def _is_metadata_key(key: str) -> bool:
    return key in {
        "id",
        "header",
        "family",
        "domain",
        "source",
        "source_file",
        "generation",
        "type",
        "consensus_sequence",
    }



# COLLATOR

class PretrainingCollator:
    """
    Pads variable-length examples for unified biological pretraining.

    Notes:
      - partner_index_labels uses:
          -100 for ignore
          -1   for unpaired
      - contact_map_labels / covariation_labels use:
          -100 for ignored cells
           0   for non-contact / negative
           1   for contact / positive
      - structure_attention_bias / evolution_attention_bias are float matrices
        padded with 0.0
      - gap_rate_labels are float labels
      - gap_rate_valid_mask explicitly disambiguates dropped/invalid regression targets

    Compatibility:
      - Supports both:
          * standardized contrastive keys:
              view1_ids, view1_attention_mask, view2_ids, view2_attention_mask
          * legacy/current transform keys:
              input_ids_2, attention_mask_2
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: CollatorConfig = CollatorConfig(),
    ):
        self.tokenizer = tokenizer
        self.config = config

        # 1D token-id tensors that may vary in length and need padding
        self.token_keys = {
            "input_ids",
            "view1_ids",
            "view2_ids",
            "wt_input_ids",
            "mut_input_ids",
            # legacy/current transform compatibility
            "input_ids_2",
        }

        # 1D boolean masks that may vary in length and need padding
        self.mask_keys = {
            "attention_mask",
            "view1_attention_mask",
            "view2_attention_mask",
            "wt_attention_mask",
            "mut_attention_mask",
            "gap_rate_valid_mask",
            # legacy/current transform compatibility
            "attention_mask_2",
        }

        self.ignore100_label_keys = {
            "mlm_labels",
            "structure_labels",
            "pairing_labels",
            "motif_labels",
            "mutation_site_labels",
            "loop_type_labels",
            "pair_distance_labels",
            "partner_index_labels",
            "conservation_labels",
        }

        self.float_label_keys = {
            "gap_rate_labels",
        }

        self.ignore100_matrix_label_keys = {
            "contact_map_labels",
            "covariation_labels",
        }

        self.float_matrix_keys = {
            "structure_attention_bias",
            "evolution_attention_bias",
        }

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor | list[Any]]:
        if not batch:
            raise ValueError("Received empty batch.")

        keys = set().union(*(item.keys() for item in batch))
        out: dict[str, torch.Tensor | list[Any]] = {}

        for key in keys:
            if any(key not in item for item in batch):
                raise KeyError(
                    f"Inconsistent batch: key '{key}' is missing from at least one sample."
                )

            values = [item[key] for item in batch]

            # Preserve string metadata as python lists
            if _is_string_list(values):
                out[key] = [str(v) for v in values]
                continue

            # Preserve selected metadata keys as python lists
            if _is_metadata_key(key):
                out[key] = list(values)
                continue

            tensor_values: list[torch.Tensor] = []
            for v in values:
                if isinstance(v, torch.Tensor):
                    tensor_values.append(v)
                else:
                    try:
                        tensor_values.append(torch.tensor(v))
                    except Exception as e:
                        raise TypeError(
                            f"Key '{key}' could not be converted to tensor. "
                            "Variable-length metadata should be converted into "
                            "fixed tensor labels inside the dataset or transform."
                        ) from e

            # 1D token ids
            
            if key in self.token_keys:
                out[key] = _pad_1d_tensors(
                    [v.long() for v in tensor_values],
                    pad_value=self.tokenizer.pad_token_id,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.long,
                )

            
            # 1D boolean masks
    
            elif key in self.mask_keys:
                out[key] = _pad_1d_tensors(
                    [v.bool() for v in tensor_values],
                    pad_value=False,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.bool,
                )

            
            # 1D ignore-index labels
        
            elif key in self.ignore100_label_keys:
                out[key] = _pad_1d_tensors(
                    [v.long() for v in tensor_values],
                    pad_value=-100,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.long,
                )

            
            # 1D float labels

            elif key in self.float_label_keys:
                out[key] = _pad_1d_tensors(
                    [v.float() for v in tensor_values],
                    pad_value=0.0,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.float32,
                )

            
            # 2D ignore-index matrices
    
            elif key in self.ignore100_matrix_label_keys:
                out[key] = _pad_2d_square_tensors(
                    [v.long() for v in tensor_values],
                    pad_value=-100,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.long,
                )

            
            # 2D float matrices
    
            elif key in self.float_matrix_keys:
                out[key] = _pad_2d_square_tensors(
                    [v.float() for v in tensor_values],
                    pad_value=0.0,
                    pad_to_multiple_of=self.config.pad_to_multiple_of,
                    dtype=torch.float32,
                )

            
            # Fallback: stack fixed-shape tensors / scalars
        
            else:
                shapes = [tuple(v.shape) for v in tensor_values]
                first_shape = shapes[0]
                if any(s != first_shape for s in shapes):
                    raise ValueError(
                        f"Key '{key}' has variable shapes across batch and is not a "
                        f"registered padded key. Shapes: {shapes[:5]}"
                        + (" ..." if len(shapes) > 5 else "")
                    )
                out[key] = torch.stack(tensor_values)

        return out


# QUICK TEST

if __name__ == "__main__":
    tokenizer = NucleotideTokenizer()
    collator = PretrainingCollator(tokenizer)

    batch = [
        {
            "input_ids": torch.tensor([1, 5, 6, 7, 2]),
            "attention_mask": torch.tensor([1, 1, 1, 1, 1], dtype=torch.bool),
            "mlm_labels": torch.tensor([-100, 5, -100, -100, -100]),
            "conservation_labels": torch.tensor([-100, 2, 4, 7, -100]),
            "gap_rate_labels": torch.tensor([0.0, 0.1, 0.0, 0.3, 0.0]),
            "gap_rate_valid_mask": torch.tensor([0, 1, 1, 1, 0], dtype=torch.bool),
            "covariation_labels": torch.tensor(
                [
                    [-100, -100, -100, -100, -100],
                    [-100,    0,    1,    0, -100],
                    [-100,    1,    0,    0, -100],
                    [-100,    0,    0,    0, -100],
                    [-100, -100, -100, -100, -100],
                ]
            ),
            # legacy/current contrastive naming
            "input_ids_2": torch.tensor([1, 5, 6, 2]),
            "attention_mask_2": torch.tensor([1, 1, 1, 1], dtype=torch.bool),
            "id": "sample_1",
        },
        {
            "input_ids": torch.tensor([1, 5, 6, 7, 8, 2]),
            "attention_mask": torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.bool),
            "mlm_labels": torch.tensor([-100, -100, 6, -100, -100, -100]),
            "conservation_labels": torch.tensor([-100, 3, 4, 5, 6, -100]),
            "gap_rate_labels": torch.tensor([0.0, 0.2, 0.0, 0.1, 0.4, 0.0]),
            "gap_rate_valid_mask": torch.tensor([0, 1, 1, 1, 1, 0], dtype=torch.bool),
            "covariation_labels": torch.tensor(
                [
                    [-100, -100, -100, -100, -100, -100],
                    [-100,    0,    1,    0,    0, -100],
                    [-100,    1,    0,    0,    1, -100],
                    [-100,    0,    0,    0,    0, -100],
                    [-100,    0,    1,    0,    0, -100],
                    [-100, -100, -100, -100, -100, -100],
                ]
            ),
            # legacy/current contrastive naming
            "input_ids_2": torch.tensor([1, 5, 6, 7, 8, 9, 2]),
            "attention_mask_2": torch.tensor([1, 1, 1, 1, 1, 1, 1], dtype=torch.bool),
            "id": "sample_2",
        },
    ]

    out = collator(batch)
    print("=== COLLATOR SMOKE TEST ===")
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"{k}: shape={tuple(v.shape)} dtype={v.dtype}")
        else:
            print(f"{k}: type={type(v).__name__} len={len(v)}")