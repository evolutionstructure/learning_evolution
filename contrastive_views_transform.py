# Contrastive Views Transform

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch

from tokenizer import NucleotideTokenizer

# Config

@dataclass(frozen=True)
class ContrastiveViewConfig:
    # subsequence cropping
    min_crop_frac: float = 0.6
    max_crop_frac: float = 1.0

    # stochastic noise
    substitution_prob: float = 0.02

    # reverse complement probability
    p_reverse_complement: float = 0.3

    # small indel noise
    p_small_indel: float = 0.1
    max_indel_len: int = 2



# helpers

def make_attention_mask(ids: torch.Tensor, tokenizer: NucleotideTokenizer):
    return ids != tokenizer.pad_token_id


def _valid_content_positions(ids: torch.Tensor, tokenizer: NucleotideTokenizer):
    ignore = {
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    }
    return [i for i, x in enumerate(ids.tolist()) if x not in ignore]


def _canonical_ids(tokenizer: NucleotideTokenizer):
    toks = ["A", "C", "G", "T", "U"]
    return [
        tokenizer.token_to_id[t]
        for t in toks
        if t in tokenizer.token_to_id
    ]


def _reverse_complement(ids: torch.Tensor, tokenizer: NucleotideTokenizer):
    comp = {
        tokenizer.token_to_id.get("A", -1): tokenizer.token_to_id.get("U", -1),
        tokenizer.token_to_id.get("U", -1): tokenizer.token_to_id.get("A", -1),
        tokenizer.token_to_id.get("T", -1): tokenizer.token_to_id.get("A", -1),
        tokenizer.token_to_id.get("C", -1): tokenizer.token_to_id.get("G", -1),
        tokenizer.token_to_id.get("G", -1): tokenizer.token_to_id.get("C", -1),
    }

    out = []
    for tok in reversed(ids.tolist()):
        out.append(comp.get(tok, tok))
    return torch.tensor(out, dtype=torch.long)



# noise ops

def _random_crop(ids: torch.Tensor, tokenizer, cfg, rng):
    valid = _valid_content_positions(ids, tokenizer)
    if not valid:
        return ids

    L = len(valid)
    frac = rng.uniform(cfg.min_crop_frac, cfg.max_crop_frac)
    span = max(1, int(L * frac))

    start_idx = rng.randint(0, L - span)
    content_positions = valid[start_idx:start_idx + span]

    cropped = ids[content_positions]
    return cropped


def _substitution_noise(ids, tokenizer, cfg, rng):
    out = ids.clone()
    canon = _canonical_ids(tokenizer)

    for i in range(out.numel()):
        if rng.random() < cfg.substitution_prob:
            out[i] = rng.choice(canon)
    return out


def _small_indel(ids, tokenizer, cfg, rng):
    if rng.random() > cfg.p_small_indel:
        return ids

    canon = _canonical_ids(tokenizer)
    out = ids.tolist()

    if len(out) < 4:
        return ids

    pos = rng.randint(0, len(out) - 1)

    if rng.random() < 0.5:
        # insertion
        k = rng.randint(1, cfg.max_indel_len)
        insert = [rng.choice(canon) for _ in range(k)]
        out = out[:pos] + insert + out[pos:]
    else:
        # deletion
        k = rng.randint(1, cfg.max_indel_len)
        out = out[:pos] + out[pos + k:]

    return torch.tensor(out, dtype=torch.long)


# main transform

class ContrastiveViewsTransform:
    """
    Generates two stochastic biological views of the same sequence.

    Designed for genomic contrastive pretraining.
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: ContrastiveViewConfig = ContrastiveViewConfig(),
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def _augment(self, ids: torch.Tensor):

        x = _random_crop(ids, self.tokenizer, self.cfg, self.rng)
        x = _substitution_noise(x, self.tokenizer, self.cfg, self.rng)
        x = _small_indel(x, self.tokenizer, self.cfg, self.rng)

        if self.rng.random() < self.cfg.p_reverse_complement:
            x = _reverse_complement(x, self.tokenizer)

        return x

    def __call__(self, sample: dict[str, Any]):

        if "input_ids" not in sample:
            raise KeyError("contrastive transform requires input_ids")

        ids: torch.Tensor = sample["input_ids"]

        v1 = self._augment(ids)
        v2 = self._augment(ids)

        return {
            "view1_ids": v1,
            "view1_attention_mask": make_attention_mask(v1, self.tokenizer),
            "view2_ids": v2,
            "view2_attention_mask": make_attention_mask(v2, self.tokenizer),
        }