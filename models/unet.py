"""U-Net image-restoration backbone with CBAM attention.

The network returns an RGB image in the [0, 1] range. The final decoder
feature map is also exposed through forward_features() so the integrated
physical-prior model can reuse the U-Net representation.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .cbam import CBAM


class DoubleConv(nn.Module):
    """Two convolution, batch-normalization, and ReLU stages."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EncoderBlock(nn.Module):
    """Feature extraction block followed by CBAM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        attention_reduction: int,
    ) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.attention = CBAM(
            out_channels,
            reduction_ratio=attention_reduction,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.conv(x))


class DecoderBlock(nn.Module):
    """Upsample, align with the encoder skip, concatenate, and refine."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        attention_reduction: int,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)
        self.attention = CBAM(
            out_channels,
            reduction_ratio=attention_reduction,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        # Handle input sizes that are not divisible by 16.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat((skip, x), dim=1)
        return self.attention(self.conv(x))


class UNetCBAM(nn.Module):
    """Four-level U-Net with CBAM on encoder, bottleneck, and decoder blocks.

    Args:
        in_channels: Number of input image channels. Use 3 for RGB.
        out_channels: Number of output image channels. Use 3 for RGB.
        base_channels: Number of feature channels in the first encoder stage.
            The remaining stages use multiples of this value.
        attention_reduction: Channel-attention reduction ratio used by CBAM.

    Input:
        Tensor shaped (batch, in_channels, height, width).

    Output:
        Tensor shaped (batch, out_channels, height, width), with values in
        [0, 1] due to the final sigmoid activation.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        attention_reduction: int = 16,
    ) -> None:
        super().__init__()

        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_channels = c1

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = EncoderBlock(in_channels, c1, attention_reduction)
        self.enc2 = EncoderBlock(c1, c2, attention_reduction)
        self.enc3 = EncoderBlock(c2, c3, attention_reduction)
        self.enc4 = EncoderBlock(c3, c4, attention_reduction)
        self.bottleneck = EncoderBlock(c4, c5, attention_reduction)

        self.dec4 = DecoderBlock(c5, c4, c4, attention_reduction)
        self.dec3 = DecoderBlock(c4, c3, c3, attention_reduction)
        self.dec2 = DecoderBlock(c3, c2, c2, attention_reduction)
        self.dec1 = DecoderBlock(c2, c1, c1, attention_reduction)

        self.output_head = nn.Conv2d(
            c1,
            out_channels,
            kernel_size=1,
        )
        self.output_activation = nn.Sigmoid()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the final decoder feature map before RGB reconstruction."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor (B, C, H, W), got {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )
        if x.shape[-2] < 16 or x.shape[-1] < 16:
            raise ValueError(
                "Input height and width must both be at least 16 pixels."
            )

        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        x5 = self.bottleneck(self.pool(x4))

        x = self.dec4(x5, x4)
        x = self.dec3(x, x3)
        x = self.dec2(x, x2)
        x = self.dec1(x, x1)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        output = self.output_head(features)
        return self.output_activation(output)
