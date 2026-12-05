"""Loss functions for supervised image dehazing."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.physical_prior import atmospheric_scattering_forward


def transmission_total_variation(transmission: torch.Tensor) -> torch.Tensor:
    """Compute a simple spatial total-variation penalty for a transmission map.

    This is a weak smoothness regularizer, not an assumption that haze is
    globally uniform. It discourages abrupt pixel-to-pixel noise while
    allowing the model to learn spatially varying transmission.
    """
    if transmission.ndim != 4:
        raise ValueError("transmission must have shape (B, 1, H, W).")

    vertical = (
        (transmission[:, :, 1:, :] - transmission[:, :, :-1, :]).abs().mean()
        if transmission.shape[-2] > 1
        else transmission.new_zeros(())
    )
    horizontal = (
        (transmission[:, :, :, 1:] - transmission[:, :, :, :-1]).abs().mean()
        if transmission.shape[-1] > 1
        else transmission.new_zeros(())
    )

    return vertical + horizontal


def compute_dehazing_loss(
    outputs: dict[str, torch.Tensor],
    hazy_image: torch.Tensor,
    clear_image: torch.Tensor,
    physical_weight: float = 0.1,
    transmission_tv_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Calculate reconstruction, physical-consistency, and TV losses.

    Total loss:
        L = L_rec + lambda_phy * L_phy + lambda_tv * L_tv

    L_rec:
        L1 distance between predicted dehazed image and clear ground truth.

    L_phy:
        L1 distance between the hazy input and the hazy image reconstructed
        from the predicted clear image, transmission map, and atmospheric
        light using the forward atmospheric scattering equation.

    L_tv:
        Total variation of the predicted transmission map.
    """
    required_keys = (
        "dehazed_image",
        "transmission",
        "atmospheric_light",
    )
    missing = [key for key in required_keys if key not in outputs]
    if missing:
        raise KeyError(f"Model outputs are missing required keys: {missing}")

    if physical_weight < 0 or transmission_tv_weight < 0:
        raise ValueError("Loss weights must be non-negative.")

    prediction = outputs["dehazed_image"]
    transmission = outputs["transmission"]
    atmospheric_light = outputs["atmospheric_light"]

    if prediction.shape != clear_image.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"ground truth shape {tuple(clear_image.shape)}."
        )
    if hazy_image.shape != clear_image.shape:
        raise ValueError("Hazy input and clear ground truth shapes must match.")

    reconstruction = F.l1_loss(prediction, clear_image)

    reconstructed_haze = atmospheric_scattering_forward(
        clear_image=prediction,
        transmission=transmission,
        atmospheric_light=atmospheric_light,
    )
    physical_consistency = F.l1_loss(reconstructed_haze, hazy_image)

    transmission_tv = transmission_total_variation(transmission)

    total = (
        reconstruction
        + physical_weight * physical_consistency
        + transmission_tv_weight * transmission_tv
    )

    return {
        "total": total,
        "reconstruction": reconstruction,
        "physical_consistency": physical_consistency,
        "transmission_tv": transmission_tv,
    }
