"""Compare inference-time residual strengths without retraining."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image, to_tensor

from config import CHECKPOINT_DIR, OUTPUT_DIR, TILE_OVERLAP, TILE_SIZE
from inference import load_trained_model, select_device
from utils.tiling import predict_tiled_residual_sweep


DEFAULT_SCALES = [0.0, 0.25, 0.5, 0.75, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a comparison of different residual strengths using "
            "one trained checkpoint and no additional training."
        )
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
        default=OUTPUT_DIR / "residual_sweep",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=DEFAULT_SCALES,
        help="Distinct residual multipliers between 0 and 1.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--tile-overlap", type=int, default=TILE_OVERLAP)
    return parser.parse_args()


def make_contact_sheet(
    input_image: Image.Image,
    predictions: list[tuple[float, Image.Image]],
    output_path: Path,
) -> None:
    """Create a labeled visual summary of the input and residual variants."""
    preview_width = 480
    preview_height = 360
    label_height = 38
    gap = 14
    columns = 3
    items: list[tuple[str, Image.Image]] = [("Input", input_image)]

    for scale, image in predictions:
        items.append((f"Residual {scale:.0%}", image))

    rows = (len(items) + columns - 1) // columns
    canvas_width = columns * preview_width + (columns + 1) * gap
    canvas_height = rows * (preview_height + label_height) + (rows + 1) * gap
    canvas = Image.new("RGB", (canvas_width, canvas_height), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for index, (label, image) in enumerate(items):
        row = index // columns
        column = index % columns
        left = gap + column * (preview_width + gap)
        top = gap + row * (preview_height + label_height + gap)

        thumbnail = image.copy()
        thumbnail.thumbnail((preview_width, preview_height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (preview_width, preview_height), (12, 12, 12))
        offset = (
            (preview_width - thumbnail.width) // 2,
            (preview_height - thumbnail.height) // 2,
        )
        tile.paste(thumbnail, offset)

        draw.text((left + 4, top + 8), label, fill=(245, 245, 245))
        canvas.paste(tile, (left, top + label_height))

    canvas.save(output_path)


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input image was not found: {args.input}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint was not found: {args.checkpoint}")
    if not args.scales:
        raise ValueError("Provide at least one residual scale.")
    if any(scale < 0.0 or scale > 1.0 for scale in args.scales):
        raise ValueError("Every residual scale must be between 0 and 1.")
    if len(set(args.scales)) != len(args.scales):
        raise ValueError("Residual scales must be unique.")
    if args.tile_size < 16:
        raise ValueError("--tile-size must be at least 16.")
    if args.tile_overlap < 0 or args.tile_overlap >= args.tile_size:
        raise ValueError("--tile-overlap must be smaller than --tile-size.")

    device = select_device(args.device)
    print(f"Residual sweep device: {device}")

    model = load_trained_model(args.checkpoint, device)

    with Image.open(args.input) as source:
        input_image = source.convert("RGB")

    input_tensor = to_tensor(input_image).unsqueeze(0).to(device)
    print(
        f"Input: {args.input} "
        f"({input_image.width} x {input_image.height})"
    )
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Residual scales: {args.scales}")
    print("Running one tiled model pass for all residual strengths...")

    predictions = predict_tiled_residual_sweep(
        model=model,
        image=input_tensor,
        residual_scales=args.scales,
        tile_size=args.tile_size,
        overlap=args.tile_overlap,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_images: list[tuple[float, Image.Image]] = []

    for scale in args.scales:
        prediction_image = to_pil_image(predictions[scale].squeeze(0).cpu())
        filename = f"residual_{int(round(scale * 100)):03d}.png"
        prediction_image.save(args.output_dir / filename)
        saved_images.append((scale, prediction_image))
        print(f"Saved {scale:.0%} residual: {args.output_dir / filename}")

    contact_path = args.output_dir / "residual_sweep_contact_sheet.png"
    make_contact_sheet(input_image, saved_images, contact_path)

    print("Residual sweep completed.")
    print(f"Contact sheet: {contact_path.resolve()}")


if __name__ == "__main__":
    main()
