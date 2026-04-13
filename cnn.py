# 1D CNN

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass(frozen=True)
class CNNConfig:
    d_model: int = 256
    hidden_dim: int = 256
    kernel_size: int = 9
    num_layers: int = 3
    dropout: float = 0.1
    use_depthwise: bool = True
    use_rmsnorm: bool = False


class ConvBlock(nn.Module):
    """
    Local motif extraction block.

    Design:
    - pre-norm
    - depthwise separable or standard conv
    - GELU
    - dropout
    - residual
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        use_depthwise: bool,
        use_rmsnorm: bool,
    ):
        super().__init__()

        padding = (kernel_size // 2) * dilation
        Norm = nn.RMSNorm if use_rmsnorm else nn.LayerNorm

        self.norm = Norm(dim)

        if use_depthwise:
            self.conv = nn.Sequential(
                nn.Conv1d(
                    in_channels=dim,
                    out_channels=dim,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation,
                    groups=dim,
                    bias=True,
                ),
                nn.Conv1d(dim, dim, kernel_size=1, bias=True),
            )
        else:
            self.conv = nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=True,
            )

        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, L, C]
        attention_mask: [B, L] where True = valid token
        """
        residual = x

        x = self.norm(x)

        # Prevent padded positions from injecting signal before convolution
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        x = x.transpose(1, 2)   # [B, C, L]
        x = self.conv(x)
        x = x.transpose(1, 2)   # [B, L, C]

        x = self.act(x)
        x = self.dropout(x)

        x = x + residual

        # Zero padded positions again after residual
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        return x


class MotifCNN(nn.Module):
    """
    CNN motif stem for nucleotide sequences.
    """

    def __init__(self, config: CNNConfig):
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(config.d_model, config.hidden_dim)

        self.layers = nn.ModuleList(
            [
                ConvBlock(
                    dim=config.hidden_dim,
                    kernel_size=config.kernel_size,
                    dilation=2 ** i,
                    dropout=config.dropout,
                    use_depthwise=config.use_depthwise,
                    use_rmsnorm=config.use_rmsnorm,
                )
                for i in range(config.num_layers)
            ]
        )

        self.output_proj = (
            nn.Identity()
            if config.hidden_dim == config.d_model
            else nn.Linear(config.hidden_dim, config.d_model)
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, L, d_model] or [L, d_model]
        attention_mask: [B, L] or [L]
        """
        squeeze = False

        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True

            if attention_mask is not None and attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)

        if x.ndim != 3:
            raise ValueError(f"x must be [B, L, C] or [L, C], got {tuple(x.shape)}")

        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            if attention_mask.shape != x.shape[:2]:
                raise ValueError(
                    f"attention_mask must have shape {x.shape[:2]}, got {tuple(attention_mask.shape)}"
                )

        x = self.input_proj(x)

        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)

        x = self.output_proj(x)

        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        if squeeze:
            x = x.squeeze(0)

        return x


CNNStem = MotifCNN


if __name__ == "__main__":
    x = torch.randn(2, 128, 256)
    mask = torch.ones(2, 128, dtype=torch.bool)
    mask[1, -10:] = False

    cnn = MotifCNN(
        CNNConfig(
            d_model=256,
            hidden_dim=256,
            kernel_size=9,
            num_layers=3,
            dropout=0.1,
            use_depthwise=True,
            use_rmsnorm=False,
        )
    )

    y = cnn(x, mask)
    print(x.shape, "->", y.shape)