# Embeddings 

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from tokenizer import NucleotideTokenizer


@dataclass(frozen=True)
class EmbeddingConfig:
    d_model: int = 256
    dropout: float = 0.1
    use_layernorm: bool = True
    embedding_init_std: float = 0.02


class NucleotideEmbeddingPipeline(nn.Module):
    """
    Modern embedding pipeline for RNA/DNA transformers.

    Pipeline:
        token ids
            -> learned embedding
            -> dropout
            -> layernorm (recommended)
            -> optional projection (future flexibility)

    No positional encoding here (RoPE is inside attention).
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: EmbeddingConfig = EmbeddingConfig(),
    ):
        super().__init__()

        self.tokenizer = tokenizer
        self.config = config

        self.token_embeddings = nn.Embedding(
            num_embeddings=tokenizer.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=tokenizer.pad_token_id,
        )

        # modern initialization
        nn.init.normal_(
            self.token_embeddings.weight,
            mean=0.0,
            std=config.embedding_init_std,
        )

        self.dropout = nn.Dropout(config.dropout)

        self.norm = (
            nn.LayerNorm(config.d_model)
            if config.use_layernorm
            else nn.Identity()
        )

        # future-proof hook (dimension change / weight tying etc.)
        self.proj = nn.Identity()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids:
            [seq_len] or [batch_size, seq_len]

        returns:
            [seq_len, d_model] or [batch_size, seq_len, d_model]
        """
        squeeze_batch = False

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
            squeeze_batch = True

        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be [seq_len] or [batch, seq_len], got {tuple(input_ids.shape)}"
            )

        x = self.token_embeddings(input_ids)

        x = self.dropout(x)
        x = self.norm(x)
        x = self.proj(x)

        if squeeze_batch:
            x = x.squeeze(0)

        return x

    
    # Convenience helpers


    def tokenize(self, seq: str) -> torch.Tensor:
        return self.tokenizer.encode_to_tensor(seq)

    def embed(self, seq: str) -> torch.Tensor:
        input_ids = self.tokenize(seq)
        return self.forward(input_ids)

    def tokenize_and_embed(
        self,
        seq: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = self.tokenize(seq)
        embeddings = self.forward(input_ids)
        return input_ids, embeddings



# Example


if __name__ == "__main__":
    tokenizer = NucleotideTokenizer()

    model = NucleotideEmbeddingPipeline(
        tokenizer=tokenizer,
        config=EmbeddingConfig(
            d_model=256,
            dropout=0.1,
            use_layernorm=True,
        ),
    )

    seq = "ACGTNACGTACGTTT"
    input_ids, embeddings = model.tokenize_and_embed(seq)

    print("token ids shape:", input_ids.shape)
    print("embeddings shape:", embeddings.shape)