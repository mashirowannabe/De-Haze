"""Memory-aware tiled inference for large outdoor images."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _tile_starts(length: int, tile_size: int, step: int) -> list[int]:
    """Return tile start positions while always covering the far image edge."""
    if length <= tile_size:
        return [0]

    starts = list(range(0, length - tile_size + 1, step))
    final_start = length - tile_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


@torch.inference_mode()
def predict_tiled(
    model: torch.nn.Module,
    image: torch.Tensor,
    tile_size: int = 256,
    overlap: int = 32,
) -> torch.Tensor:
    """Run a dictionary-output dehazing model on overlapping image tiles.

    Args:
        model: Model returning a dictionary with the 'dehazed_image' key.
        image: One RGB image tensor shaped (1, 3, H, W), in [0, 1].
        tile_size: Square tile size used for each forward pass.
        overlap: Number of overlapping pixels between neighboring tiles.

    Returns:
        Reconstructed RGB tensor shaped (1, 3, H, W).

    Overlapping predictions are blended with a strictly positive Hann window
    to reduce visible seams. Small images are padded on the right/bottom and
    cropped back to their original dimensions after prediction.
    """
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError("image must have shape (1, 3, H, W).")
    if tile_size < 16:
        raise ValueError("tile_size must be at least 16.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size.")

    original_height, original_width = image.shape[-2:]
    pad_bottom = max(0, tile_size - original_height)
    pad_right = max(0, tile_size - original_width)

    if pad_bottom or pad_right:
        image = F.pad(
            image,
            (0, pad_right, 0, pad_bottom),
            mode="replicate",
        )

    height, width = image.shape[-2:]
    step = tile_size - overlap

    y_starts = _tile_starts(height, tile_size, step)
    x_starts = _tile_starts(width, tile_size, step)

    window_1d = torch.hann_window(
        tile_size + 2,
        periodic=False,
        device=image.device,
        dtype=image.dtype,
    )[1:-1].clamp_min(1e-3)
    window_2d = torch.outer(window_1d, window_1d).view(1, 1, tile_size, tile_size)

    output_sum: torch.Tensor | None = None
    weight_sum = image.new_zeros((1, 1, height, width))

    for top in y_starts:
        for left in x_starts:
            tile = image[:, :, top : top + tile_size, left : left + tile_size]
            result = model(tile)

            if not isinstance(result, dict) or "dehazed_image" not in result:
                raise TypeError(
                    "The model must return a dictionary containing "
                    "'dehazed_image'."
                )

            predicted_tile = result["dehazed_image"]
            if predicted_tile.shape != tile.shape:
                raise ValueError(
                    "Predicted tile shape must match input tile shape; "
                    f"got {tuple(predicted_tile.shape)} and {tuple(tile.shape)}."
                )

            if output_sum is None:
                output_sum = image.new_zeros(
                    (1, predicted_tile.shape[1], height, width)
                )

            output_sum[
                :, :, top : top + tile_size, left : left + tile_size
            ] += predicted_tile * window_2d

            weight_sum[
                :, :, top : top + tile_size, left : left + tile_size
            ] += window_2d

    if output_sum is None:
        raise RuntimeError("No image tiles were processed.")

    blended = output_sum / weight_sum.clamp_min(1e-8)
    return blended[:, :, :original_height, :original_width].clamp(0.0, 1.0)


@torch.inference_mode()
def predict_tiled_residual_sweep(
    model: torch.nn.Module,
    image: torch.Tensor,
    residual_scales: list[float],
    tile_size: int = 256,
    overlap: int = 32,
) -> dict[float, torch.Tensor]:
    """Generate multiple residual-scaled predictions in one tiled model pass.

    For each tile, this applies:
        J_alpha = clamp(J_physical + alpha * residual, 0, 1)

    The clipping is performed per tile before overlap blending, matching the
    model's normal inference behavior when alpha=1.0. This makes visual
    residual-scaling comparisons consistent with the existing tiled pipeline.

    Args:
        model: DualAttentionUNet returning physical_image and residual.
        image: One RGB tensor shaped (1, 3, H, W), values in [0, 1].
        residual_scales: Distinct scale values in [0, 1].
        tile_size: Square tile size.
        overlap: Overlap in pixels between adjacent tiles.

    Returns:
        Dictionary mapping each residual scale to a dehazed tensor.
    """
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError("image must have shape (1, 3, H, W).")
    if not residual_scales:
        raise ValueError("At least one residual scale must be supplied.")
    if len(set(residual_scales)) != len(residual_scales):
        raise ValueError("Residual scales must be unique.")
    if any(scale < 0.0 or scale > 1.0 for scale in residual_scales):
        raise ValueError("Each residual scale must be between 0 and 1.")
    if tile_size < 16:
        raise ValueError("tile_size must be at least 16.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size.")

    original_height, original_width = image.shape[-2:]
    pad_bottom = max(0, tile_size - original_height)
    pad_right = max(0, tile_size - original_width)

    if pad_bottom or pad_right:
        image = F.pad(
            image,
            (0, pad_right, 0, pad_bottom),
            mode="replicate",
        )

    height, width = image.shape[-2:]
    step = tile_size - overlap
    y_starts = _tile_starts(height, tile_size, step)
    x_starts = _tile_starts(width, tile_size, step)

    window_1d = torch.hann_window(
        tile_size + 2,
        periodic=False,
        device=image.device,
        dtype=image.dtype,
    )[1:-1].clamp_min(1e-3)
    window = torch.outer(window_1d, window_1d).view(1, 1, tile_size, tile_size)

    output_sums: dict[float, torch.Tensor] = {}
    weight_sum = image.new_zeros((1, 1, height, width))

    for top in y_starts:
        for left in x_starts:
            tile = image[:, :, top : top + tile_size, left : left + tile_size]
            outputs = model(tile)

            if "physical_image" not in outputs or "residual" not in outputs:
                raise KeyError(
                    "The model must return both 'physical_image' and 'residual'."
                )

            physical = outputs["physical_image"]
            residual = outputs["residual"]

            if physical.shape != tile.shape or residual.shape != tile.shape:
                raise ValueError(
                    "Physical image and residual shapes must match the input tile."
                )

            for scale in residual_scales:
                prediction = (physical + scale * residual).clamp(0.0, 1.0)

                if scale not in output_sums:
                    output_sums[scale] = image.new_zeros(
                        (1, prediction.shape[1], height, width)
                    )

                output_sums[scale][
                    :, :, top : top + tile_size, left : left + tile_size
                ] += prediction * window

            weight_sum[
                :, :, top : top + tile_size, left : left + tile_size
            ] += window

    denominator = weight_sum.clamp_min(1e-8)
    return {
        scale: (output / denominator)[:, :, :original_height, :original_width].clamp(0.0, 1.0)
        for scale, output in output_sums.items()
    }
