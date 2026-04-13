# fitness_head.py


from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


# CONFIG

@dataclass(frozen=True)
class FitnessHeadConfig:
    # token-level hidden width from encoder last_hidden_state
    token_dim: int = 256

    # pooled width from encoder pooled_output
    # For current GenomicModel:
    #   pooled_dim = token_dim * 2 when global tokens are enabled
    #   pooled_dim = token_dim otherwise
    pooled_dim: int = 512

    hidden_dim: int = 512
    depth: int = 2
    dropout: float = 0.2

    predict_uncertainty: bool = True
    use_attention_pooling: bool = True

    # engineered / evolutionary side features
    extra_feature_dim: int = 0
    use_extra_features: bool = True
    extra_feature_hidden_dim: int = 256

    # gated fusion
    use_gated_fusion: bool = True


# POOLING

class AttentionPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        x: [B, L, D]
        mask: [B, L] where True = valid
        """
        if x.ndim != 3:
            raise ValueError(f"AttentionPooling expects x [B, L, D], got {tuple(x.shape)}")

        scores = self.attn(x).squeeze(-1)  # [B, L]

        if mask is not None:
            if mask.ndim != 2 or mask.shape != x.shape[:2]:
                raise ValueError(
                    f"AttentionPooling mask must have shape {x.shape[:2]}, got {tuple(mask.shape)}"
                )
            mask = mask.bool()
            scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores, dim=-1)
        return torch.sum(weights.unsqueeze(-1) * x, dim=1)  # [B, D]


class MeanPooling(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        x: [B, L, D]
        mask: [B, L] where True = valid
        """
        if x.ndim != 3:
            raise ValueError(f"MeanPooling expects x [B, L, D], got {tuple(x.shape)}")

        if mask is None:
            return x.mean(dim=1)

        if mask.ndim != 2 or mask.shape != x.shape[:2]:
            raise ValueError(
                f"MeanPooling mask must have shape {x.shape[:2]}, got {tuple(mask.shape)}"
            )

        mask = mask.bool().unsqueeze(-1)  # [B, L, 1]
        summed = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1)
        return summed / denom



# HEAD

class FitnessHead(nn.Module):
    """
    Supports:
    - WT/MUT pair mode (preferred)
    - single-sequence fallback
    - engineered / evolutionary extra features

    Core sequence features:

    Pair mode:
      [wt_pooled, wt_token, mut_pooled, mut_token,
       pooled_delta, token_delta, abs_pooled_delta, abs_token_delta,
       pooled_prod, token_prod]

    Single mode:
      [pooled_output, token_pool]

    Optional side features:
      extra_features -> LayerNorm -> MLP projection -> gated fusion

    Output:
      - prediction
      - optional log_variance
    """

    def __init__(self, config: FitnessHeadConfig):
        super().__init__()

        self.cfg = config

        if config.use_attention_pooling:
            self.pool = AttentionPooling(config.token_dim)
        else:
            self.pool = MeanPooling()

        
        # Base feature widths

        # Pair-mode feature width:
        #   wt_pooled         : pooled_dim
        #   wt_token          : token_dim
        #   mut_pooled        : pooled_dim
        #   mut_token         : token_dim
        #   pooled_delta      : pooled_dim
        #   token_delta       : token_dim
        #   abs_pooled_delta  : pooled_dim
        #   abs_token_delta   : token_dim
        #   pooled_prod       : pooled_dim
        #   token_prod        : token_dim
        self.pair_input_dim = 5 * config.pooled_dim + 5 * config.token_dim

        # Single-mode feature width:
        #   pooled_output     : pooled_dim
        #   token_pool        : token_dim
        self.single_input_dim = config.pooled_dim + config.token_dim

        self.pair_mlp = self._build_mlp(self.pair_input_dim)
        self.single_mlp = self._build_mlp(self.single_input_dim)

        
        # Extra feature projection
    
        self.use_extra_features = bool(config.use_extra_features and config.extra_feature_dim > 0)

        if self.use_extra_features:
            self.feature_proj = nn.Sequential(
                nn.LayerNorm(config.extra_feature_dim),
                nn.Linear(config.extra_feature_dim, config.extra_feature_hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.extra_feature_hidden_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
        else:
            self.feature_proj = None

    
        # Fusion
        
        if self.use_extra_features:
            if config.use_gated_fusion:
                self.fusion_gate = nn.Sequential(
                    nn.Linear(config.hidden_dim * 2, config.hidden_dim),
                    nn.GELU(),
                    nn.Linear(config.hidden_dim, config.hidden_dim),
                    nn.Sigmoid(),
                )
                fused_dim = config.hidden_dim
            else:
                fused_dim = config.hidden_dim * 2
        else:
            self.fusion_gate = None
            fused_dim = config.hidden_dim

        self.post_fusion = nn.Sequential(
            nn.Linear(fused_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        out_dim = 2 if config.predict_uncertainty else 1
        self.out = nn.Linear(config.hidden_dim, out_dim)

    def _build_mlp(self, input_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        dim = input_dim

        for _ in range(self.cfg.depth):
            layers.append(nn.Linear(dim, self.cfg.hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.cfg.dropout))
            dim = self.cfg.hidden_dim

        return nn.Sequential(*layers)

    
    # Validation helpers


    def _validate_pooled(
        self,
        x: torch.Tensor,
        *,
        name: str,
    ) -> None:
        if x.ndim != 2:
            raise ValueError(f"{name} must be [B, D], got {tuple(x.shape)}")
        if x.size(-1) != self.cfg.pooled_dim:
            raise ValueError(
                f"{name} last dim mismatch: expected pooled_dim={self.cfg.pooled_dim}, "
                f"got {x.size(-1)}"
            )

    def _validate_hidden(
        self,
        x: torch.Tensor,
        *,
        name: str,
    ) -> None:
        if x.ndim != 3:
            raise ValueError(f"{name} must be [B, L, D], got {tuple(x.shape)}")
        if x.size(-1) != self.cfg.token_dim:
            raise ValueError(
                f"{name} last dim mismatch: expected token_dim={self.cfg.token_dim}, "
                f"got {x.size(-1)}"
            )

    def _validate_mask(
        self,
        mask: torch.Tensor | None,
        *,
        expected_shape: tuple[int, int],
        name: str,
    ) -> None:
        if mask is None:
            return
        if mask.ndim != 2 or tuple(mask.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {tuple(mask.shape)}"
            )

    def _validate_extra_features(
        self,
        extra_features: torch.Tensor | None,
        *,
        batch_size: int,
    ) -> None:
        if extra_features is None:
            return

        if extra_features.ndim != 2:
            raise ValueError(
                f"extra_features must be [B, F], got {tuple(extra_features.shape)}"
            )
        if extra_features.size(0) != batch_size:
            raise ValueError(
                f"extra_features batch mismatch: expected {batch_size}, got {extra_features.size(0)}"
            )
        if self.cfg.extra_feature_dim > 0 and extra_features.size(1) != self.cfg.extra_feature_dim:
            raise ValueError(
                f"extra_features last dim mismatch: expected {self.cfg.extra_feature_dim}, "
                f"got {extra_features.size(1)}"
            )


    # Fusion

    def _fuse_with_extra_features(
        self,
        seq_repr: torch.Tensor,
        extra_features: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        seq_repr: [B, H]
        extra_features: [B, F] or None
        """
        if not self.use_extra_features or extra_features is None:
            return self.post_fusion(seq_repr)

        feat_repr = self.feature_proj(extra_features)  # [B, H]

        if self.fusion_gate is not None:
            gate_in = torch.cat([seq_repr, feat_repr], dim=-1)  # [B, 2H]
            gate = self.fusion_gate(gate_in)  # [B, H]
            fused = gate * seq_repr + (1.0 - gate) * feat_repr
        else:
            fused = torch.cat([seq_repr, feat_repr], dim=-1)

        return self.post_fusion(fused)


    # Forward

    def forward(
        self,
        *,
        # pair mode
        wt_pooled: torch.Tensor | None = None,
        mut_pooled: torch.Tensor | None = None,
        wt_hidden: torch.Tensor | None = None,
        mut_hidden: torch.Tensor | None = None,
        wt_mask: torch.Tensor | None = None,
        mut_mask: torch.Tensor | None = None,
        # single mode
        pooled_output: torch.Tensor | None = None,
        last_hidden_state: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        # optional side features
        extra_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # ----------------------------------------------------
        # PAIR MODE (preferred)
        # ----------------------------------------------------
        if wt_pooled is not None and mut_pooled is not None:
            if wt_hidden is None or mut_hidden is None:
                raise ValueError("wt_hidden and mut_hidden are required in pair mode")

            self._validate_pooled(wt_pooled, name="wt_pooled")
            self._validate_pooled(mut_pooled, name="mut_pooled")
            self._validate_hidden(wt_hidden, name="wt_hidden")
            self._validate_hidden(mut_hidden, name="mut_hidden")
            self._validate_mask(wt_mask, expected_shape=wt_hidden.shape[:2], name="wt_mask")
            self._validate_mask(mut_mask, expected_shape=mut_hidden.shape[:2], name="mut_mask")
            self._validate_extra_features(extra_features, batch_size=wt_pooled.size(0))

            wt_token = self.pool(wt_hidden, wt_mask)     # [B, token_dim]
            mut_token = self.pool(mut_hidden, mut_mask)  # [B, token_dim]

            pooled_delta = mut_pooled - wt_pooled
            token_delta = mut_token - wt_token

            pooled_prod = wt_pooled * mut_pooled
            token_prod = wt_token * mut_token

            x = torch.cat(
                [
                    wt_pooled,
                    wt_token,
                    mut_pooled,
                    mut_token,
                    pooled_delta,
                    token_delta,
                    torch.abs(pooled_delta),
                    torch.abs(token_delta),
                    pooled_prod,
                    token_prod,
                ],
                dim=-1,
            )

            x = self.pair_mlp(x)
            x = self._fuse_with_extra_features(x, extra_features)

        # SINGLE MODE
        
        else:
            if pooled_output is None or last_hidden_state is None:
                raise ValueError(
                    "pooled_output and last_hidden_state are required in single mode"
                )

            self._validate_pooled(pooled_output, name="pooled_output")
            self._validate_hidden(last_hidden_state, name="last_hidden_state")
            self._validate_mask(
                attention_mask,
                expected_shape=last_hidden_state.shape[:2],
                name="attention_mask",
            )
            self._validate_extra_features(extra_features, batch_size=pooled_output.size(0))

            token_pool = self.pool(last_hidden_state, attention_mask)  # [B, token_dim]

            x = torch.cat([pooled_output, token_pool], dim=-1)
            x = self.single_mlp(x)
            x = self._fuse_with_extra_features(x, extra_features)

        out = self.out(x)

        if self.cfg.predict_uncertainty:
            mean = out[..., 0]
            log_var = out[..., 1].clamp(-10, 10)

            return {
                "prediction": mean,
                "log_variance": log_var,
            }

        return {
            "prediction": out.squeeze(-1),
        }



# QUICK TEST


if __name__ == "__main__":
    B = 4
    L = 32
    token_dim = 256
    pooled_dim = 512
    extra_dim = 40

    head = FitnessHead(
        FitnessHeadConfig(
            token_dim=token_dim,
            pooled_dim=pooled_dim,
            hidden_dim=512,
            depth=2,
            dropout=0.2,
            predict_uncertainty=True,
            use_attention_pooling=True,
            extra_feature_dim=extra_dim,
            use_extra_features=True,
            extra_feature_hidden_dim=256,
            use_gated_fusion=True,
        )
    )

    # pair mode
    wt_hidden = torch.randn(B, L, token_dim)
    mut_hidden = torch.randn(B, L, token_dim)
    wt_pooled = torch.randn(B, pooled_dim)
    mut_pooled = torch.randn(B, pooled_dim)
    wt_mask = torch.ones(B, L, dtype=torch.bool)
    mut_mask = torch.ones(B, L, dtype=torch.bool)
    extra = torch.randn(B, extra_dim)

    pair_out = head(
        wt_pooled=wt_pooled,
        mut_pooled=mut_pooled,
        wt_hidden=wt_hidden,
        mut_hidden=mut_hidden,
        wt_mask=wt_mask,
        mut_mask=mut_mask,
        extra_features=extra,
    )
    print("pair prediction:", pair_out["prediction"].shape)
    print("pair log_variance:", pair_out["log_variance"].shape)

    # single mode
    single_hidden = torch.randn(B, L, token_dim)
    single_pooled = torch.randn(B, pooled_dim)
    single_mask = torch.ones(B, L, dtype=torch.bool)
    extra2 = torch.randn(B, extra_dim)

    single_out = head(
        pooled_output=single_pooled,
        last_hidden_state=single_hidden,
        attention_mask=single_mask,
        extra_features=extra2,
    )
    print("single prediction:", single_out["prediction"].shape)
    print("single log_variance:", single_out["log_variance"].shape)