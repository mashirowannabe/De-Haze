"""Loss functions for supervised image dehazing."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.physical_prior import atmospheric_scattering_forward


def transmission_total_variation(transmission: torch.Tensor) -> torch.Tensor:
    """Penalize noisy pixel-to-pixel changes in a spatial transmission map."""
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


def sobel_gradient_consistency(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compare Sobel edge gradients of the predicted and target RGB images.

    Matching horizontal and vertical gradients encourages the output to
    preserve the location and strength of real edges from the ground truth,
    while discouraging extra bright/dark outlines around thin structures.

    Args:
        prediction: Predicted RGB image, shape (B, 3, H, W).
        target: Ground-truth RGB image with the same shape.

    Returns:
        Mean L1 difference between horizontal and vertical Sobel responses.
    """
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("prediction and target must have shape (B, C, H, W).")
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match.")
    if prediction.shape[1] != 3:
        raise ValueError("Sobel gradient consistency expects RGB images.")
    if min(prediction.shape[-2:]) < 3:
        raise ValueError("Images must be at least 3x3 for Sobel gradients.")

    sobel_x = prediction.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(-1, -2).contiguous()

    channels = prediction.shape[1]
    sobel_x = sobel_x.repeat(channels, 1, 1, 1)
    sobel_y = sobel_y.repeat(channels, 1, 1, 1)

    pred_dx = F.conv2d(prediction, sobel_x, padding=1, groups=channels)
    pred_dy = F.conv2d(prediction, sobel_y, padding=1, groups=channels)
    target_dx = F.conv2d(target, sobel_x, padding=1, groups=channels)
    target_dy = F.conv2d(target, sobel_y, padding=1, groups=channels)

    horizontal_loss = F.l1_loss(pred_dx, target_dx)
    vertical_loss = F.l1_loss(pred_dy, target_dy)

    return 0.5 * (horizontal_loss + vertical_loss)


def compute_dehazing_loss(
    outputs: dict[str, torch.Tensor],
    hazy_image: torch.Tensor,
    clear_image: torch.Tensor,
    physical_weight: float = 0.1,
    transmission_tv_weight: float = 0.01,
    gradient_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Calculate reconstruction, physical, transmission-TV, and edge losses.

    Total loss:
        L = L_rec + lambda_phy * L_phy + lambda_tv * L_tv + lambda_grad * L_grad

    L_rec:
        L1 distance between predicted dehazed image and clear ground truth.

    L_phy:
        L1 distance between the hazy input and the hazy image reconstructed
        from the predicted clear image, transmission map, and atmospheric
        light using the forward atmospheric scattering equation.

    L_tv:
        Total variation of the predicted transmission map.

    L_grad:
        Sobel-gradient consistency between predicted and clear RGB images.
    """
    required_keys = (
        "dehazed_image",
        "transmission",
        "atmospheric_light",
    )
    missing = [key for key in required_keys if key not in outputs]
    if missing:
        raise KeyError(f"Model outputs are missing required keys: {missing}")

    if min(physical_weight, transmission_tv_weight, gradient_weight) < 0:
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
    gradient_consistency = sobel_gradient_consistency(prediction, clear_image)

    total = (
        reconstruction
        + physical_weight * physical_consistency
        + transmission_tv_weight * transmission_tv
        + gradient_weight * gradient_consistency
    )

    return {
        "total": total,
        "reconstruction": reconstruction,
        "physical_consistency": physical_consistency,
        "transmission_tv": transmission_tv,
        "gradient_consistency": gradient_consistency,
    }
