# transformer_encoder.py

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F



# CONFIG


@dataclass(frozen=True)
class TransformerConfig:
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 8
    ffn_multiplier: int = 4
    dropout: float = 0.1

    rope_base: float = 10000.0

    use_sdpa: bool = True
    is_causal: bool = False

    # NEW
    use_rmsnorm: bool = True
    structure_bias_init: float = 0.1



# RoPE (correct + cached)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float):
        super().__init__()

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q, k):
        B, H, L, D = q.shape

        pos = torch.arange(L, device=q.device).float()
        freqs = torch.outer(pos, self.inv_freq)

        cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
        sin = torch.sin(freqs).repeat_interleave(2, dim=-1)

        cos = cos[None, None].to(q.dtype)
        sin = sin[None, None].to(q.dtype)

        def rotate(x):
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            out = torch.empty_like(x)
            out[..., 0::2] = -x2
            out[..., 1::2] = x1
            return out

        q = q * cos + rotate(q) * sin
        k = k * cos + rotate(k) * sin

        return q, k


# Attention

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.dropout_p = config.dropout
        self.use_sdpa = config.use_sdpa
        self.is_causal = config.is_causal

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)

        self.rope = RotaryEmbedding(self.head_dim, config.rope_base)

        # learnable structure bias scaling
        self.structure_scale = nn.Parameter(
            torch.tensor(config.structure_bias_init)
        )

    def forward(self, x, mask=None, structure_bias=None):
        B, L, D = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k)

        
        # SDPA FAST PATH

        if self.use_sdpa and structure_bias is None:
            attn_mask = None

            if mask is not None:
                attn_mask = mask[:, None, None, :]

            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=self.is_causal,
            )

        
        # MANUAL (with structure bias)
        
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            if mask is not None:
                scores = scores.masked_fill(
                    ~mask[:, None, None, :],
                    torch.finfo(scores.dtype).min,
                )

            if self.is_causal:
                causal = torch.triu(
                    torch.ones(L, L, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                scores = scores.masked_fill(
                    causal[None, None],
                    torch.finfo(scores.dtype).min,
                )

            # gated structure bias
            if structure_bias is not None:
                scores = scores + self.structure_scale * structure_bias[:, None]

            probs = F.softmax(scores, dim=-1)
            probs = F.dropout(probs, p=self.dropout_p, training=self.training)

            out = torch.matmul(probs, v)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(out)


# FFN (SwiGLU)

class SwiGLU(nn.Module):
    def __init__(self, d_model, mult, dropout):
        super().__init__()
        hidden = d_model * mult

        self.w1 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.silu(self.w1(x)) * self.w2(x)
        x = self.dropout(x)
        return self.out(x)


# Block (Pre-Norm, stable)

class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        Norm = nn.RMSNorm if config.use_rmsnorm else nn.LayerNorm

        self.norm1 = Norm(config.d_model)
        self.norm2 = Norm(config.d_model)

        self.attn = MultiHeadSelfAttention(config)
        self.ffn = SwiGLU(config.d_model, config.ffn_multiplier, config.dropout)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None, structure_bias=None):
        x = x + self.dropout(
            self.attn(self.norm1(x), mask, structure_bias)
        )

        x = x + self.dropout(self.ffn(self.norm2(x)))

        return x


# Encoder

class TransformerEncoder(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )

        Norm = nn.RMSNorm if config.use_rmsnorm else nn.LayerNorm
        self.final_norm = Norm(config.d_model)

    def forward(self, x, mask=None, structure_bias=None):
        if mask is not None:
            mask = mask.bool()

        for layer in self.layers:
            x = layer(x, mask, structure_bias)

            if mask is not None:
                x = x * mask.unsqueeze(-1)

        x = self.final_norm(x)

        if mask is not None:
            x = x * mask.unsqueeze(-1)

        return x