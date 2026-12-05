"""Learnable atmospheric-scattering physical prior.

The module estimates a spatial transmission map and global atmospheric
light from U-Net features, then applies the inverse atmospheric scattering
equation to obtain an initial clear-image estimate.

This is a trainable physical-guidance module; its estimates are not expected
to be meaningful until the complete model has been trained.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def inverse_atmospheric_scattering(
    hazy_image: torch.Tensor,
    transmission: torch.Tensor,
    atmospheric_light: torch.Tensor,
    min_transmission: float = 0.05,
) -> torch.Tensor:
    """Estimate a clear image from a hazy image and atmospheric parameters.

    Implements:
        J(x) = (I(x) - A * (1 - t(x))) / max(t(x), t_min)

    Expected shapes:
        hazy_image:       (B, 3, H, W)
        transmission:     (B, 1, H, W) or broadcast-compatible
        atmospheric_light:(B, 3, 1, 1) or broadcast-compatible

    The returned image is clipped to [0, 1].
    """
    if not 0.0 < min_transmission <= 1.0:
        raise ValueError("min_transmission must be in the interval (0, 1].")
    if hazy_image.ndim != 4:
        raise ValueError("hazy_image must have shape (B, C, H, W).")
    if transmission.ndim != 4:
        raise ValueError("transmission must have shape (B, 1, H, W).")
    if atmospheric_light.ndim != 4:
        raise ValueError("atmospheric_light must have shape (B, C, 1, 1).")
    if hazy_image.shape[0] != transmission.shape[0]:
        raise ValueError("hazy_image and transmission batch sizes must match.")
    if hazy_image.shape[0] != atmospheric_light.shape[0]:
        raise ValueError(
            "hazy_image and atmospheric_light batch sizes must match."
        )
    if hazy_image.shape[-2:] != transmission.shape[-2:]:
        transmission = F.interpolate(
            transmission,
            size=hazy_image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    transmission = transmission.clamp(min=min_transmission, max=1.0)
    clear_estimate = (
        hazy_image - atmospheric_light * (1.0 - transmission)
    ) / transmission

    return clear_estimate.clamp(0.0, 1.0)


def atmospheric_scattering_forward(
    clear_image: torch.Tensor,
    transmission: torch.Tensor,
    atmospheric_light: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct a hazy observation using the atmospheric scattering model.

    Implements:
        I(x) = J(x) * t(x) + A * (1 - t(x))

    This function is useful for a physical-consistency loss during training.
    """
    if clear_image.ndim != 4:
        raise ValueError("clear_image must have shape (B, C, H, W).")
    if transmission.ndim != 4:
        raise ValueError("transmission must have shape (B, 1, H, W).")
    if atmospheric_light.ndim != 4:
        raise ValueError("atmospheric_light must have shape (B, C, 1, 1).")

    if clear_image.shape[0] != transmission.shape[0]:
        raise ValueError("clear_image and transmission batch sizes must match.")
    if clear_image.shape[0] != atmospheric_light.shape[0]:
        raise ValueError(
            "clear_image and atmospheric_light batch sizes must match."
        )
    if clear_image.shape[-2:] != transmission.shape[-2:]:
        transmission = F.interpolate(
            transmission,
            size=clear_image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    return clear_image * transmission + atmospheric_light * (1.0 - transmission)


class AtmosphericScatteringPhysicalPrior(nn.Module):
    """Estimate atmospheric parameters from U-Net features.

    The transmission estimator predicts a per-pixel map t(x). The atmospheric
    light estimator uses global average pooling to predict one RGB atmospheric
    light value per image.

    Args:
        feature_channels: Number of channels in the U-Net decoder feature map.
        image_channels: Number of image channels (3 for RGB).
        hidden_channels: Intermediate channels in the estimation heads.
        min_transmission: Lower bound used during physical inversion.
    """

    def __init__(
        self,
        feature_channels: int = 32,
        image_channels: int = 3,
        hidden_channels: int = 16,
        min_transmission: float = 0.05,
    ) -> None:
        super().__init__()

        if feature_channels <= 0 or image_channels <= 0:
            raise ValueError("feature_channels and image_channels must be positive.")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive.")
        if not 0.0 < min_transmission <= 1.0:
            raise ValueError("min_transmission must be in the interval (0, 1].")

        self.feature_channels = feature_channels
        self.image_channels = image_channels
        self.min_transmission = min_transmission

        self.transmission_head = nn.Sequential(
            nn.Conv2d(
                feature_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.atmospheric_light_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feature_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, image_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        features: torch.Tensor,
        hazy_image: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict physical parameters and an initial dehazed image.

        Args:
            features: U-Net decoder features shaped (B, feature_channels, h, w).
            hazy_image: Input RGB image shaped (B, image_channels, H, W).

        Returns:
            Dictionary with:
                physical_image: Initial clear-image estimate, shape (B, C, H, W).
                transmission: Estimated transmission map, shape (B, 1, H, W).
                atmospheric_light: Estimated global atmospheric light,
                    shape (B, C, 1, 1).
        """
        if features.ndim != 4:
            raise ValueError("features must have shape (B, C, H, W).")
        if hazy_image.ndim != 4:
            raise ValueError("hazy_image must have shape (B, C, H, W).")
        if features.shape[0] != hazy_image.shape[0]:
            raise ValueError("features and hazy_image batch sizes must match.")
        if features.shape[1] != self.feature_channels:
            raise ValueError(
                f"Expected {self.feature_channels} feature channels, "
                f"got {features.shape[1]}."
            )
        if hazy_image.shape[1] != self.image_channels:
            raise ValueError(
                f"Expected {self.image_channels} image channels, "
                f"got {hazy_image.shape[1]}."
            )

        transmission = self.transmission_head(features)
        if transmission.shape[-2:] != hazy_image.shape[-2:]:
            transmission = F.interpolate(
                transmission,
                size=hazy_image.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        transmission = transmission.clamp(
            min=self.min_transmission,
            max=1.0,
        )

        atmospheric_light = self.atmospheric_light_head(features)

        physical_image = inverse_atmospheric_scattering(
            hazy_image=hazy_image,
            transmission=transmission,
            atmospheric_light=atmospheric_light,
            min_transmission=self.min_transmission,
        )

        return {
            "physical_image": physical_image,
            "transmission": transmission,
            "atmospheric_light": atmospheric_light,
        }
