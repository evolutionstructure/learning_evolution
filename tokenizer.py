#tokenizer

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch


@dataclass(frozen=True)
class TokenizerConfig:
    add_bos: bool = True
    add_eos: bool = True
    map_t_to_u: bool = True
    allow_ambiguous_iupac: bool = True


class NucleotideTokenizer:
    PAD = "[PAD]"
    BOS = "[BOS]"
    EOS = "[EOS]"
    MASK = "[MASK]"
    UNK = "[UNK]"

    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()

        special_tokens = [self.PAD, self.BOS, self.EOS, self.MASK, self.UNK]
        canonical_tokens = ["A", "C", "G", "T", "U", "N"]
        ambiguous_tokens = ["R", "Y", "S", "W", "K", "M", "B", "D", "H", "V"]

        base_tokens = (
            canonical_tokens + ambiguous_tokens
            if self.config.allow_ambiguous_iupac
            else canonical_tokens
        )

        self.id_to_token = special_tokens + base_tokens
        self.token_to_id = {tok: i for i, tok in enumerate(self.id_to_token)}

        self.pad_token_id = self.token_to_id[self.PAD]
        self.bos_token_id = self.token_to_id[self.BOS]
        self.eos_token_id = self.token_to_id[self.EOS]
        self.mask_token_id = self.token_to_id[self.MASK]
        self.unk_token_id = self.token_to_id[self.UNK]

        self._skip_bytes = {
            ord(" "), ord("\t"), ord("\n"), ord("\r"), ord("\v"), ord("\f")
        }
        self._t_id = self.token_to_id["T"]
        self._u_id = self.token_to_id["U"]

        lut = [self.unk_token_id] * 256

        def register(ch: str, token: str) -> None:
            lut[ord(ch)] = self.token_to_id[token]
            lut[ord(ch.lower())] = self.token_to_id[token]

        for ch in ["A", "C", "G", "T", "U", "N"]:
            register(ch, ch)

        if self.config.allow_ambiguous_iupac:
            for ch in ["R", "Y", "S", "W", "K", "M", "B", "D", "H", "V"]:
                register(ch, ch)

        self._lut = lut

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_bytes(self, seq: bytes) -> List[int]:
        out: List[int] = []
        append = out.append
        lut = self._lut
        skip = self._skip_bytes

        if self.config.add_bos:
            append(self.bos_token_id)

        for b in seq:
            if b in skip:
                continue
            tok_id = lut[b]
            if self.config.map_t_to_u and tok_id == self._t_id:
                tok_id = self._u_id
            append(tok_id)

        if self.config.add_eos:
            append(self.eos_token_id)

        return out

    def encode(self, seq: str) -> List[int]:
        return self.encode_bytes(seq.encode("ascii", errors="ignore"))

    def encode_to_tensor(self, seq: str) -> torch.Tensor:
        return torch.tensor(self.encode(seq), dtype=torch.long)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special_ids = {
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.mask_token_id,
        }

        out = []
        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_token):
                out.append(self.UNK)
                continue
            if skip_special_tokens and idx in special_ids:
                continue
            out.append(self.id_to_token[idx])

        return "".join(out)
