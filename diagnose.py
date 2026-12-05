"""Inspect internal outputs of a trained dehazing model on one image.

Saves:
- input.png
- physical_reconstruction.png
- final_dehazed.png
- transmission_map.png
- residual_magnitude.png (per-image normalized visualization; qualitative only)
- atmospheric_light.txt

This tool is for diagnosis, not quantitative evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor

from config import CHECKPOINT_DIR, OUTPUT_DIR, TILE_OVERLAP, TILE_SIZE
from inference import load_trained_model, select_device
from utils.tiling import _tile_starts


@torch.inference_mode()
def predict_tiled_diagnostics(
    model: torch.nn.Module,
    image: torch.Tensor,
    tile_size: int = 256,
    overlap: int = 32,
) -> dict[str, torch.Tensor]:
    """Blend spatial model outputs from overlapping tiles and average A."""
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
        image = F.pad(image, (0, pad_right, 0, pad_bottom), mode="replicate")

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

    spatial_keys = (
        "dehazed_image",
        "physical_image",
        "residual",
        "transmission",
    )
    output_sums: dict[str, torch.Tensor] = {}
    weight_sum = image.new_zeros((1, 1, height, width))
    atmospheric_values: list[torch.Tensor] = []

    for top in y_starts:
        for left in x_starts:
            tile = image[:, :, top : top + tile_size, left : left + tile_size]
            outputs = model(tile)

            for key in spatial_keys:
                if key not in outputs:
                    raise KeyError(f"Model output is missing '{key}'.")
                value = outputs[key]
                if value.ndim != 4 or value.shape[-2:] != (tile_size, tile_size):
                    raise ValueError(
                        f"Output '{key}' has unexpected tile shape {tuple(value.shape)}."
                    )

                if key not in output_sums:
                    output_sums[key] = image.new_zeros(
                        (1, value.shape[1], height, width)
                    )

                output_sums[key][
                    :, :, top : top + tile_size, left : left + tile_size
                ] += value * window

            if "atmospheric_light" not in outputs:
                raise KeyError("Model output is missing 'atmospheric_light'.")
            atmospheric_values.append(outputs["atmospheric_light"])

            weight_sum[
                :, :, top : top + tile_size, left : left + tile_size
            ] += window

    denominator = weight_sum.clamp_min(1e-8)
    blended = {
        key: value / denominator
        for key, value in output_sums.items()
    }
    blended["atmospheric_light"] = torch.stack(
        atmospheric_values, dim=0
    ).mean(dim=0)

    for key in spatial_keys:
        blended[key] = blended[key][:, :, :original_height, :original_width]

    return blended


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save intermediate dehazing outputs for visual diagnosis."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DIR / "best_model.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR / "diagnostics",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--tile-overlap", type=int, default=TILE_OVERLAP)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input image was not found: {args.input}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint was not found: {args.checkpoint}")

    device = select_device(args.device)
    print(f"Diagnostic device: {device}")
    model = load_trained_model(args.checkpoint, device)

    with Image.open(args.input) as source:
        original = source.convert("RGB")

    image_tensor = to_tensor(original).unsqueeze(0).to(device)
    print(f"Input: {args.input} ({original.width} x {original.height})")

    outputs = predict_tiled_diagnostics(
        model,
        image_tensor,
        tile_size=args.tile_size,
        overlap=args.tile_overlap,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    to_pil_image(image_tensor.squeeze(0).cpu()).save(args.output_dir / "input.png")
    to_pil_image(
        outputs["physical_image"].squeeze(0).cpu().clamp(0.0, 1.0)
    ).save(args.output_dir / "physical_reconstruction.png")
    to_pil_image(
        outputs["dehazed_image"].squeeze(0).cpu().clamp(0.0, 1.0)
    ).save(args.output_dir / "final_dehazed.png")
    to_pil_image(
        outputs["transmission"].squeeze(0).cpu().clamp(0.0, 1.0)
    ).save(args.output_dir / "transmission_map.png")

    residual_magnitude = outputs["residual"].abs().mean(dim=1, keepdim=True)
    # Normalize only for visibility. This image is a qualitative heatmap,
    # not a calibrated measure of physical residual magnitude.
    residual_max = residual_magnitude.max().clamp_min(1e-8)
    residual_visual = (residual_magnitude / residual_max).clamp(0.0, 1.0)
    to_pil_image(residual_visual.squeeze(0).cpu()).save(
        args.output_dir / "residual_magnitude.png"
    )
    torch.save(
        outputs["residual"].detach().cpu(),
        args.output_dir / "residual_tensor.pt",
    )

    atmospheric_light = outputs["atmospheric_light"].detach().cpu().view(-1)
    with (args.output_dir / "atmospheric_light.txt").open(
        "w", encoding="utf-8"
    ) as file:
        values = ", ".join(f"{value:.6f}" for value in atmospheric_light.tolist())
        file.write(f"Estimated RGB atmospheric light: {values}\n")

    print("Diagnostics saved:")
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file():
            print(f"  {path}")


if __name__ == "__main__":
    main()
