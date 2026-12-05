"""Convolutional Block Attention Module (CBAM).

CBAM applies channel attention followed by spatial attention to a feature map.
Reference: Woo et al., "CBAM: Convolutional Block Attention Module" (ECCV 2018).
"""

from __future__ import annotations

import torch
from torch import nn


class ChannelAttention(nn.Module):
    """Reweight feature channels using average- and max-pooled descriptors."""

    def __init__(self, channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than zero.")
        if reduction_ratio <= 0:
            raise ValueError("reduction_ratio must be greater than zero.")

        hidden_channels = max(channels // reduction_ratio, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # The same MLP is shared by both pooled descriptors.
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D feature tensor (B, C, H, W), got {tuple(x.shape)}."
            )

        avg_descriptor = self.shared_mlp(self.avg_pool(x))
        max_descriptor = self.shared_mlp(self.max_pool(x))
        attention = self.sigmoid(avg_descriptor + max_descriptor)

        return x * attention


class SpatialAttention(nn.Module):
    """Reweight spatial locations using channel-wise average and max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()

        if kernel_size not in (3, 7):
            raise ValueError("kernel_size must be either 3 or 7.")

        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D feature tensor (B, C, H, W), got {tuple(x.shape)}."
            )

        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.max(x, dim=1, keepdim=True).values
        descriptor = torch.cat((avg_map, max_map), dim=1)

        attention = self.sigmoid(self.conv(descriptor))
        return x * attention


class CBAM(nn.Module):
    """Sequential channel and spatial attention."""

    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(
            channels=channels,
            reduction_ratio=reduction_ratio,
        )
        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x
