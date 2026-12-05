"""Image-quality metrics for dehazing evaluation."""

from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _to_hwc_numpy(image: torch.Tensor) -> np.ndarray:
    """Convert a 3-channel CHW or single-item BCHW tensor to RGB HWC numpy."""
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a torch.Tensor.")

    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError("Metric calculation expects a single image per call.")
        image = image[0]

    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected an RGB image tensor with shape (3, H, W).")

    return (
        image.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )


def calculate_psnr_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[float, float]:
    """Calculate PSNR and SSIM for one RGB prediction/target image pair.

    Tensors may have shape (3, H, W) or (1, 3, H, W), with values in [0, 1].
    """
    prediction_np = _to_hwc_numpy(prediction)
    target_np = _to_hwc_numpy(target)

    if prediction_np.shape != target_np.shape:
        raise ValueError(
            f"Prediction shape {prediction_np.shape} does not match "
            f"target shape {target_np.shape}."
        )

    if min(prediction_np.shape[:2]) < 7:
        raise ValueError("Images must be at least 7x7 pixels for SSIM.")

    psnr_value = peak_signal_noise_ratio(
        target_np,
        prediction_np,
        data_range=1.0,
    )
    ssim_value = structural_similarity(
        target_np,
        prediction_np,
        data_range=1.0,
        channel_axis=-1,
    )

    return float(psnr_value), float(ssim_value)
