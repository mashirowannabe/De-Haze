"""Integrated Dual-Attention U-Net with an atmospheric-scattering prior.

Pipeline:
    hazy RGB image
        -> U-Net + CBAM feature extraction
        -> transmission and atmospheric-light estimation
        -> inverse atmospheric-scattering reconstruction
        -> residual refinement
        -> dehazed RGB image

The model returns a dictionary so training can supervise the final image and
inspect the predicted physical parameters.
"""

from __future__ import annotations

import torch
from torch import nn

from .physical_prior import AtmosphericScatteringPhysicalPrior
from .unet import UNetCBAM


class DualAttentionUNet(nn.Module):
    """Integrated U-Net + CBAM + atmospheric-scattering physical-prior model.

    Args:
        in_channels: Number of input channels (3 for RGB).
        out_channels: Number of output channels (3 for RGB).
        base_channels: First-stage U-Net feature width.
        attention_reduction: Channel reduction ratio used in CBAM.
        min_transmission: Minimum transmission used during physical inversion.

    Forward input:
        hazy_image: Float tensor shaped (B, 3, H, W), normally in [0, 1].

    Forward output:
        A dictionary containing:
            dehazed_image: Final refined image, shape (B, 3, H, W).
            physical_image: Initial physical reconstruction.
            residual: Learned correction added to the physical reconstruction.
            transmission: Estimated transmission map, shape (B, 1, H, W).
            atmospheric_light: Estimated atmospheric light,
                shape (B, 3, 1, 1).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        attention_reduction: int = 16,
        min_transmission: float = 0.05,
    ) -> None:
        super().__init__()

        if in_channels != 3 or out_channels != 3:
            raise ValueError(
                "The current physical-prior implementation expects RGB "
                "input and output (3 channels)."
            )

        self.backbone = UNetCBAM(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            attention_reduction=attention_reduction,
        )

        self.physical_prior = AtmosphericScatteringPhysicalPrior(
            feature_channels=self.backbone.feature_channels,
            image_channels=out_channels,
            min_transmission=min_transmission,
        )

        # The refinement head combines learned U-Net features, the original
        # hazy image, and the physics-based initial reconstruction.
        refinement_input_channels = (
            self.backbone.feature_channels + in_channels + out_channels
        )
        hidden_channels = max(base_channels // 2, 8)

        self.refinement_head = nn.Sequential(
            nn.Conv2d(
                refinement_input_channels,
                base_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
        )

        # Start from the physical estimate. The refinement branch learns
        # corrections during training instead of injecting random noise
        # into the initial reconstruction.
        final_layer = self.refinement_head[-1]
        nn.init.zeros_(final_layer.weight)
        if final_layer.bias is not None:
            nn.init.zeros_(final_layer.bias)

    def forward(self, hazy_image: torch.Tensor) -> dict[str, torch.Tensor]:
        if hazy_image.ndim != 4:
            raise ValueError(
                "hazy_image must have shape (B, 3, H, W)."
            )
        if hazy_image.shape[1] != 3:
            raise ValueError(
                f"Expected an RGB image with 3 channels, got {hazy_image.shape[1]}."
            )
        if hazy_image.shape[-2] < 16 or hazy_image.shape[-1] < 16:
            raise ValueError(
                "Input height and width must both be at least 16 pixels."
            )

        features = self.backbone.forward_features(hazy_image)
        physical_outputs = self.physical_prior(features, hazy_image)
        physical_image = physical_outputs["physical_image"]

        refinement_input = torch.cat(
            (features, hazy_image, physical_image),
            dim=1,
        )
        residual = self.refinement_head(refinement_input)

        dehazed_image = (physical_image + residual).clamp(0.0, 1.0)

        return {
            "dehazed_image": dehazed_image,
            "physical_image": physical_image,
            "residual": residual,
            "transmission": physical_outputs["transmission"],
            "atmospheric_light": physical_outputs["atmospheric_light"],
        }
