"""Create one visual diagnosis sheet per NH-HAZE image.

Each sheet contains: hazy input, ground truth, final dehazed output,
physical reconstruction, transmission map, and residual magnitude.
The residual visualization is normalized per image for qualitative inspection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_pil_image, to_tensor

from config import CHECKPOINT_DIR, NH_HAZE_DIR, OUTPUT_DIR
from diagnose import predict_tiled_diagnostics
from inference import load_trained_model, select_device


def find_image(dataset_dir: Path, image_id: str, suffix: str) -> Path:
    candidates = [
        dataset_dir / f"{image_id}_{suffix}.png",
        dataset_dir / f"{image_id}_{suffix}.jpg",
        dataset_dir / f"{image_id}_{suffix}.jpeg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {image_id}_{suffix} image in {dataset_dir}. "
        f"Expected one of: {', '.join(p.name for p in candidates)}"
    )


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (20, 20, 20))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_sheet(
    image_id: str,
    panels: list[tuple[str, Image.Image]],
    atmospheric_light: list[float],
    output_path: Path,
) -> None:
    tile_w, tile_h = 480, 320
    label_h, gap, margin = 38, 18, 24
    columns = 2
    rows = (len(panels) + columns - 1) // columns
    header_h, footer_h = 64, 48
    width = margin * 2 + columns * tile_w + gap * (columns - 1)
    height = header_h + margin + rows * (label_h + tile_h) + gap * (rows - 1) + footer_h

    sheet = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((margin, 20), f"NH-HAZE | Image {image_id} | Dehazing diagnosis", fill="white", font=font)

    for index, (label, image) in enumerate(panels):
        row, col = divmod(index, columns)
        x = margin + col * (tile_w + gap)
        y = header_h + row * (label_h + tile_h + gap)
        draw.text((x + 3, y + 10), label, fill=(245, 245, 245), font=font)
        sheet.paste(fit_image(image, (tile_w, tile_h)), (x, y + label_h))

    a_text = "Estimated Atmospheric Light RGB: " + ", ".join(f"{v:.6f}" for v in atmospheric_light)
    draw.text((margin, height - footer_h + 14), a_text, fill=(210, 210, 210), font=font)
    sheet.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create six-panel NH-HAZE visual diagnosis sheets.")
    parser.add_argument("--image-ids", nargs="+", required=True, help="Image IDs, e.g. 08 48 02 41.")
    parser.add_argument("--dataset-dir", type=Path, default=NH_HAZE_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pth")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "visual_reports")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    device = select_device(args.device)
    print(f"Visual report device: {device}")
    model = load_trained_model(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for image_id in args.image_ids:
        hazy_path = find_image(args.dataset_dir, image_id, "hazy")
        gt_path = find_image(args.dataset_dir, image_id, "GT")
        with Image.open(hazy_path) as source:
            hazy = source.convert("RGB")
        with Image.open(gt_path) as source:
            ground_truth = source.convert("RGB")

        if hazy.size != ground_truth.size:
            raise ValueError(f"Image {image_id}: hazy and GT dimensions differ.")

        tensor = to_tensor(hazy).unsqueeze(0).to(device)
        outputs = predict_tiled_diagnostics(
            model, tensor, tile_size=args.tile_size, overlap=args.tile_overlap
        )

        physical = to_pil_image(outputs["physical_image"].squeeze(0).cpu().clamp(0, 1))
        final = to_pil_image(outputs["dehazed_image"].squeeze(0).cpu().clamp(0, 1))
        transmission_tensor = outputs["transmission"].squeeze(0).cpu().clamp(0, 1)
        transmission = to_pil_image(transmission_tensor)
        residual = outputs["residual"].abs().mean(dim=1, keepdim=True)
        residual = residual / residual.max().clamp_min(1e-8)
        residual_image = to_pil_image(residual.squeeze(0).cpu().clamp(0, 1))

        atmospheric_light = outputs["atmospheric_light"].detach().cpu().view(-1).tolist()
        panels = [
            ("1. Hazy input", hazy),
            ("2. Ground truth", ground_truth),
            ("3. Final dehazed", final),
            ("4. Physical reconstruction", physical),
            ("5. Transmission map", transmission),
            ("6. Residual magnitude (normalized)", residual_image),
        ]
        output_path = args.output_dir / f"{image_id}_visual_report.png"
        make_sheet(image_id, panels, atmospheric_light, output_path)
        print(f"Saved: {output_path.resolve()}")

    print("All visual diagnosis sheets completed.")


if __name__ == "__main__":
    main()
