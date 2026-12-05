"""Train the Dual-Attention U-Net dehazing prototype."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    BASE_CHANNELS,
    CHECKPOINT_DIR,
    EPOCHS,
    LEARNING_RATE,
    NH_HAZE_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    IMAGE_SIZE,
    MIN_TRANSMISSION,
    PHYSICAL_LOSS_WEIGHT,
    TRANSMISSION_TV_WEIGHT,
    GRADIENT_LOSS_WEIGHT,
    TILE_SIZE,
    TILE_OVERLAP,
)
from models import DualAttentionUNet
from utils.dataset_loader import create_dataloaders
from utils.losses import compute_dehazing_loss
from utils.metrics import calculate_psnr_ssim
from utils.tiling import predict_tiled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Dual-Attention U-Net dehazing model."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patch-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--physical-weight", type=float, default=PHYSICAL_LOSS_WEIGHT)
    parser.add_argument("--tv-weight", type=float, default=TRANSMISSION_TV_WEIGHT)
    parser.add_argument("--gradient-weight", type=float, default=GRADIENT_LOSS_WEIGHT)
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional name for separate checkpoint and output folders; preserves existing runs.",
    )
    parser.add_argument("--base-channels", type=int, default=BASE_CHANNELS)
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--tile-overlap", type=int, default=TILE_OVERLAP)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device. 'auto' selects CUDA when available.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=NH_HAZE_DIR,
        help="Folder containing paired *_hazy.png and *_GT.png images.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. Check your PyTorch "
                "installation or run with --device cpu."
            )
        return torch.device("cuda")

    if device_arg == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    tile_size: int,
    tile_overlap: int,
) -> tuple[float, float]:
    """Evaluate full validation images using memory-aware tiled inference."""
    model.eval()
    psnr_values: list[float] = []
    ssim_values: list[float] = []

    with torch.inference_mode():
        for hazy_image, clear_image in val_loader:
            hazy_image = hazy_image.to(device, non_blocking=True)
            prediction = predict_tiled(
                model,
                hazy_image,
                tile_size=tile_size,
                overlap=tile_overlap,
            )

            psnr_value, ssim_value = calculate_psnr_ssim(
                prediction,
                clear_image,
            )
            psnr_values.append(psnr_value)
            ssim_values.append(ssim_value)

    if not psnr_values:
        raise RuntimeError("Validation loader is empty.")

    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


def train() -> None:
    args = parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than zero.")
    if args.batch_size <= 0 or args.patch_size < 16:
        raise ValueError("--batch-size must be positive and --patch-size >= 16.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be greater than zero.")
    if args.gradient_weight < 0:
        raise ValueError("--gradient-weight must be non-negative.")
    if args.physical_weight < 0 or args.tv_weight < 0:
        raise ValueError("Loss weights must be non-negative.")
    if args.experiment_name is not None:
        experiment_name = args.experiment_name.strip()
        if not experiment_name or Path(experiment_name).name != experiment_name or experiment_name in {".", ".."}:
            raise ValueError("--experiment-name must be a simple folder name.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if args.tile_size < 16:
        raise ValueError("--tile-size must be at least 16.")
    if args.tile_overlap < 0 or args.tile_overlap >= args.tile_size:
        raise ValueError("--tile-overlap must be smaller than --tile-size.")

    set_seed(RANDOM_SEED)
    device = select_device(args.device)
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    train_loader, val_loader, _ = create_dataloaders(
        dataset_dir=args.dataset_dir,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        seed=RANDOM_SEED,
        num_workers=args.num_workers,
    )

    model = DualAttentionUNet(
        base_channels=args.base_channels,
        min_transmission=MIN_TRANSMISSION,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )

    run_checkpoint_dir = CHECKPOINT_DIR
    run_output_dir = OUTPUT_DIR
    if args.experiment_name is not None:
        run_checkpoint_dir = CHECKPOINT_DIR / experiment_name
        run_output_dir = OUTPUT_DIR / experiment_name

    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_output_dir / "training_history.csv"
    best_checkpoint_path = run_checkpoint_dir / "best_model.pth"
    last_checkpoint_path = run_checkpoint_dir / "last_checkpoint.pth"

    best_val_psnr = float("-inf")

    with history_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "epoch",
                "train_total_loss",
                "train_reconstruction_loss",
                "train_physical_loss",
                "train_transmission_tv",
                "train_gradient_loss",
                "val_psnr",
                "val_ssim",
                "learning_rate",
            ],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_totals = {
                "total": 0.0,
                "reconstruction": 0.0,
                "physical_consistency": 0.0,
                "transmission_tv": 0.0,
                "gradient_consistency": 0.0,
            }

            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch}/{args.epochs}",
                leave=True,
            )

            for hazy_image, clear_image in progress:
                hazy_image = hazy_image.to(device, non_blocking=True)
                clear_image = clear_image.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(hazy_image)

                losses = compute_dehazing_loss(
                    outputs=outputs,
                    hazy_image=hazy_image,
                    clear_image=clear_image,
                    physical_weight=args.physical_weight,
                    transmission_tv_weight=args.tv_weight,
                    gradient_weight=args.gradient_weight,
                )

                if not torch.isfinite(losses["total"]):
                    raise RuntimeError(
                        "Non-finite loss detected. Stop training and inspect "
                        "the inputs, learning rate, and model outputs."
                    )

                losses["total"].backward()
                optimizer.step()

                for key in loss_totals:
                    loss_totals[key] += float(losses[key].detach().item())

                progress.set_postfix(
                    loss=f"{losses['total'].item():.4f}",
                    rec=f"{losses['reconstruction'].item():.4f}",
                    phy=f"{losses['physical_consistency'].item():.4f}",
                    grad=f"{losses['gradient_consistency'].item():.4f}",
                )

            number_of_batches = len(train_loader)
            if number_of_batches == 0:
                raise RuntimeError("Training loader is empty.")

            averages = {
                key: value / number_of_batches
                for key, value in loss_totals.items()
            }

            val_psnr, val_ssim = validate(
                model=model,
                val_loader=val_loader,
                device=device,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
            )
            scheduler.step(val_psnr)

            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch}: "
                f"train_loss={averages['total']:.5f}, "
                f"val_PSNR={val_psnr:.4f}, "
                f"val_SSIM={val_ssim:.4f}, "
                f"lr={current_lr:.2e}"
            )

            writer.writerow(
                {
                    "epoch": epoch,
                    "train_total_loss": averages["total"],
                    "train_reconstruction_loss": averages["reconstruction"],
                    "train_physical_loss": averages["physical_consistency"],
                    "train_transmission_tv": averages["transmission_tv"],
                    "train_gradient_loss": averages["gradient_consistency"],
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "learning_rate": current_lr,
                }
            )
            csv_file.flush()

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_psnr": val_psnr,
                "val_ssim": val_ssim,
                "model_config": {
                    "base_channels": args.base_channels,
                    "min_transmission": MIN_TRANSMISSION,
                },
                "training_config": vars(args),
            }
            torch.save(checkpoint, last_checkpoint_path)

            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                torch.save(checkpoint, best_checkpoint_path)
                print(f"Saved new best checkpoint: {best_checkpoint_path}")

    print("\nTraining finished.")
    print(f"Best validation PSNR: {best_val_psnr:.4f}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    train()
