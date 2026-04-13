# model.py


from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from transformer_encoder import TransformerConfig, TransformerEncoder
from embeddings import EmbeddingConfig, NucleotideEmbeddingPipeline
from cnn import CNNConfig, MotifCNN


# CONFIG

@dataclass(frozen=True)
class GenomicModelConfig:
    embedding: EmbeddingConfig = EmbeddingConfig()
    cnn: CNNConfig = CNNConfig()
    transformer: TransformerConfig = TransformerConfig()
    num_global_tokens: int = 2


# MODEL

class GenomicModel(nn.Module):
    """
    Backbone:
      token ids
        -> embedding pipeline
        -> CNN local feature extractor
        -> optional learned global tokens
        -> transformer encoder
        -> normalized hidden states

    Returns:
      {
        "last_hidden_state": [B, L, D],   # content tokens only
        "pooled_output":     [B, D],      # pooled global representation
      }
    """

    def __init__(self, tokenizer, config: GenomicModelConfig):
        super().__init__()

        self.config = config
        d_model = int(config.embedding.d_model)

        if int(config.transformer.d_model) != d_model:
            raise ValueError(
                f"Embedding dim and transformer dim must match, got "
                f"embedding.d_model={config.embedding.d_model} and "
                f"transformer.d_model={config.transformer.d_model}"
            )

        if int(config.cnn.d_model) != d_model:
            raise ValueError(
                f"Embedding dim and CNN dim must match, got "
                f"embedding.d_model={config.embedding.d_model} and "
                f"cnn.d_model={config.cnn.d_model}"
            )

        
        # Embedding
        
        self.embedding = NucleotideEmbeddingPipeline(
            tokenizer=tokenizer,
            config=config.embedding,
        )


        # CNN local motif extractor
    
        self.cnn = MotifCNN(config.cnn)

        
        # Transformer global context encoder
    
        self.transformer = TransformerEncoder(config.transformer)

        
        # Learned global tokens
        
        self.num_global_tokens = int(config.num_global_tokens)
        if self.num_global_tokens < 0:
            raise ValueError(f"num_global_tokens must be >= 0, got {self.num_global_tokens}")

        if self.num_global_tokens > 0:
            self.global_tokens = nn.Parameter(torch.randn(self.num_global_tokens, d_model))
        else:
            self.register_parameter("global_tokens", None)

        
        # Final normalization
    
        self.norm = nn.LayerNorm(d_model)

    
    # Freezing utilities
    

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def freeze_embedding(self) -> None:
        for p in self.embedding.parameters():
            p.requires_grad = False

    def freeze_cnn(self) -> None:
        for p in self.cnn.parameters():
            p.requires_grad = False

    def freeze_transformer(self, n_layers: int | None = None) -> None:
        """
        Freeze:
          - all transformer layers if n_layers is None
          - first n_layers if n_layers is provided
        """
        if n_layers is None:
            for p in self.transformer.parameters():
                p.requires_grad = False
            return

        n_layers = int(n_layers)
        if n_layers < 0:
            raise ValueError(f"n_layers must be >= 0, got {n_layers}")

        if not hasattr(self.transformer, "layers"):
            raise AttributeError("TransformerEncoder is missing expected attribute 'layers'.")

        for i, layer in enumerate(self.transformer.layers):
            if i < n_layers:
                for p in layer.parameters():
                    p.requires_grad = False

    
    # Helpers


    def _align_structure_bias(
        self,
        structure_bias: torch.Tensor | None,
        *,
        batch_size: int,
        total_len: int,
    ) -> torch.Tensor | None:
        """
        Accepts either:
          - [B, total_len, total_len] already aligned to transformer input
          - [B, content_len, content_len] aligned only to content tokens

        If global tokens are present and the bias is content-only, this pads
        the bias with zeros in the global-token rows/cols at the front:

            [ 0   0 ]
            [ 0  bias ]

        Returns:
          - None
          - aligned [B, total_len, total_len]
        """
        if structure_bias is None:
            return None

        if not isinstance(structure_bias, torch.Tensor):
            raise TypeError(
                f"structure_bias must be a torch.Tensor or None, got {type(structure_bias).__name__}"
            )

        if structure_bias.ndim != 3:
            raise ValueError(
                f"structure_bias must be [B, L, L], got {tuple(structure_bias.shape)}"
            )

        b, l1, l2 = structure_bias.shape
        if b != batch_size:
            raise ValueError(
                f"structure_bias batch mismatch: expected B={batch_size}, got {b}"
            )

        if l1 != l2:
            raise ValueError(
                f"structure_bias must be square [B, L, L], got {tuple(structure_bias.shape)}"
            )

        # already aligned
        if l1 == total_len:
            return structure_bias

        content_len = total_len - self.num_global_tokens

        # content-only bias -> pad for front global tokens
        if self.num_global_tokens > 0 and l1 == content_len:
            padded = structure_bias.new_zeros((b, total_len, total_len))
            padded[:, self.num_global_tokens:, self.num_global_tokens:] = structure_bias
            return padded

        raise ValueError(
            f"structure_bias shape mismatch: got {tuple(structure_bias.shape)}, "
            f"expected either ({batch_size}, {total_len}, {total_len}) "
            f"or ({batch_size}, {content_len}, {content_len})"
        )


    # Forward


    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structure_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
          input_ids:      [B, L] long
          attention_mask: [B, L] bool
          structure_bias: optional [B, T, T] float
                          Can be either:
                            - content-only [B, L, L]
                            - full transformer length [B, G+L, G+L]

        Returns:
          dict with:
            - last_hidden_state: [B, L_content, D]
            - pooled_output:     [B, D]
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")

        if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask must have shape {tuple(input_ids.shape)}, "
                f"got {tuple(attention_mask.shape)}"
            )

        attention_mask = attention_mask.bool()

    
        # Embedding
        
        x = self.embedding(input_ids)  # [B, L, D]

        
        # CNN local features
    
        x = self.cnn(x, attention_mask=attention_mask)  # [B, L, D]

        
        # Add learned global tokens
        
        B, L, D = x.shape

        if self.num_global_tokens > 0:
            global_tokens = self.global_tokens.unsqueeze(0).expand(B, -1, -1)  # [B, G, D]
            x = torch.cat([global_tokens, x], dim=1)  # [B, G+L, D]

            global_mask = torch.ones(
                (B, self.num_global_tokens),
                dtype=torch.bool,
                device=attention_mask.device,
            )
            full_attention_mask = torch.cat([global_mask, attention_mask], dim=1)  # [B, G+L]
        else:
            full_attention_mask = attention_mask

        
        # Align structure bias to transformer length
        
        structure_bias = self._align_structure_bias(
            structure_bias,
            batch_size=B,
            total_len=x.size(1),
        )

        
        # Transformer
    
        x = self.transformer(
            x,
            mask=full_attention_mask,
            structure_bias=structure_bias,
        )

        x = self.norm(x)

    
        # Split pooled vs content tokens
    
        if self.num_global_tokens > 0:
            pooled = x[:, :self.num_global_tokens].mean(dim=1)   # [B, D]
            hidden = x[:, self.num_global_tokens:]               # [B, L, D]
        else:
            mask_f = attention_mask.unsqueeze(-1).to(x.dtype)    # [B, L, 1]
            pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            hidden = x

        return {
            "last_hidden_state": hidden,
            "pooled_output": pooled,
        }



# Quick test


if __name__ == "__main__":
    from tokenizer import NucleotideTokenizer, TokenizerConfig

    tokenizer = NucleotideTokenizer(TokenizerConfig())

    model = GenomicModel(
        tokenizer=tokenizer,
        config=GenomicModelConfig(
            embedding=EmbeddingConfig(d_model=256),
            cnn=CNNConfig(d_model=256, hidden_dim=256),
            transformer=TransformerConfig(d_model=256, num_heads=8, num_layers=4),
            num_global_tokens=2,
        ),
    )

    seqs = ["ACGUACGUACGU", "GGGAAAUUUCCC"]
    encoded = [tokenizer.encode_to_tensor(s) for s in seqs]
    max_len = max(x.numel() for x in encoded)

    padded = []
    masks = []
    for x in encoded:
        pad = max_len - x.numel()
        padded.append(torch.cat([x, torch.full((pad,), tokenizer.pad_token_id, dtype=torch.long)]))
        masks.append(torch.cat([torch.ones(x.numel(), dtype=torch.bool), torch.zeros(pad, dtype=torch.bool)]))

    input_ids = torch.stack(padded)
    attention_mask = torch.stack(masks)

    # content-only bias smoke test
    content_len = input_ids.size(1)
    structure_bias = torch.zeros((input_ids.size(0), content_len, content_len), dtype=torch.float32)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        structure_bias=structure_bias,
    )

    print("last_hidden_state:", tuple(out["last_hidden_state"].shape))
    print("pooled_output:", tuple(out["pooled_output"].shape))