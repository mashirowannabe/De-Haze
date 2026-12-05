"""Paired NH-HAZE dataset utilities.

Expected local layout:
    De-Haze/
    └── dataset/
        └── NH-HAZE/
            ├── 01_hazy.png
            ├── 01_GT.png
            ├── 02_hazy.png
            ├── 02_GT.png
            └── ...

The loader pairs files by their shared image identifier, splits original
images before random cropping, and applies identical spatial transforms to
each hazy/ground-truth pair.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


@dataclass(frozen=True)
class ImagePair:
    """Paths to one hazy image and its corresponding ground-truth image."""

    image_id: str
    hazy_path: Path
    clear_path: Path


def _natural_sort_key(value: str) -> list[object]:
    """Sort identifiers naturally, so 2 comes before 10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def discover_pairs(dataset_dir: str | Path) -> list[ImagePair]:
    """Find and validate pairs named '<id>_hazy.png' and '<id>_GT.png'.

    Args:
        dataset_dir: Directory containing the original NH-HAZE image files.

    Returns:
        A naturally sorted list of validated image pairs.

    Raises:
        FileNotFoundError: If the directory or hazy images are missing, or
            if one or more hazy images do not have a matching GT image.
    """
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory was not found: {dataset_dir}\n"
            "Expected a folder containing files such as 01_hazy.png and "
            "01_GT.png."
        )

    hazy_files = sorted(
        dataset_dir.glob("*_hazy.png"),
        key=lambda path: _natural_sort_key(path.name),
    )

    if not hazy_files:
        raise FileNotFoundError(
            f"No '*_hazy.png' files were found in: {dataset_dir}\n"
            "Check the folder location and file naming convention."
        )

    pairs: list[ImagePair] = []
    missing_gt: list[str] = []

    for hazy_path in hazy_files:
        image_id = hazy_path.name[: -len("_hazy.png")]
        clear_path = dataset_dir / f"{image_id}_GT.png"

        if not clear_path.is_file():
            missing_gt.append(clear_path.name)
            continue

        pairs.append(
            ImagePair(
                image_id=image_id,
                hazy_path=hazy_path,
                clear_path=clear_path,
            )
        )

    if missing_gt:
        missing_list = "\n".join(f"  - {name}" for name in missing_gt)
        raise FileNotFoundError(
            "Some hazy images do not have matching ground-truth files:\n"
            f"{missing_list}\n"
            "Each '<id>_hazy.png' file must have a matching '<id>_GT.png'."
        )

    return pairs


def split_pairs(
    pairs: Sequence[ImagePair],
    train_ratio: float = 0.82,
    val_ratio: float = 0.09,
    seed: int = 42,
) -> tuple[list[ImagePair], list[ImagePair], list[ImagePair]]:
    """Split original image pairs into train, validation, and test sets.

    With the default ratios and 55 image pairs, the split is 45/5/5.
    Splitting happens before cropping, so patches from one original image
    cannot leak across different subsets.

    The test ratio is the remaining fraction: 1 - train_ratio - val_ratio.
    """
    if not pairs:
        raise ValueError("Cannot split the dataset because no image pairs exist.")

    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError(
            "Ratios must satisfy: train_ratio > 0, val_ratio > 0, "
            "and train_ratio + val_ratio < 1."
        )

    shuffled_pairs = list(pairs)
    random.Random(seed).shuffle(shuffled_pairs)

    total = len(shuffled_pairs)
    train_count = int(round(total * train_ratio))
    val_count = int(round(total * val_ratio))

    # Keep at least one original pair in every subset.
    train_count = max(1, train_count)
    val_count = max(1, val_count)

    if train_count + val_count >= total:
        raise ValueError(
            f"Not enough image pairs ({total}) for the requested split. "
            "At least three pairs are required."
        )

    train_pairs = shuffled_pairs[:train_count]
    val_pairs = shuffled_pairs[train_count : train_count + val_count]
    test_pairs = shuffled_pairs[train_count + val_count :]

    return train_pairs, val_pairs, test_pairs


class PairedHazeDataset(Dataset):
    """Load paired hazy and clear images as RGB float tensors in [0, 1].

    Args:
        pairs: Image pairs returned by :func:`discover_pairs` or
            :func:`split_pairs`.
        patch_size: Optional square crop size for training. Set to None to
            keep the original image dimensions.
        augment: If True, apply random horizontal flipping to both images
            using the same decision.
    """

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        patch_size: int | None = None,
        augment: bool = False,
    ) -> None:
        if patch_size is not None and patch_size <= 0:
            raise ValueError("patch_size must be a positive integer or None.")

        self.pairs = list(pairs)
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[index]

        with Image.open(pair.hazy_path) as image:
            hazy_image = image.convert("RGB")

        with Image.open(pair.clear_path) as image:
            clear_image = image.convert("RGB")

        if hazy_image.size != clear_image.size:
            raise ValueError(
                f"Image dimensions do not match for pair '{pair.image_id}': "
                f"hazy={hazy_image.size}, ground truth={clear_image.size}."
            )

        if self.patch_size is not None:
            width, height = hazy_image.size
            if height < self.patch_size or width < self.patch_size:
                raise ValueError(
                    f"Image pair '{pair.image_id}' has size "
                    f"{width}x{height}, which is smaller than the requested "
                    f"{self.patch_size}x{self.patch_size} crop."
                )

            top = random.randint(0, height - self.patch_size)
            left = random.randint(0, width - self.patch_size)

            # Apply the exact same crop coordinates to both images.
            hazy_image = TF.crop(
                hazy_image, top, left, self.patch_size, self.patch_size
            )
            clear_image = TF.crop(
                clear_image, top, left, self.patch_size, self.patch_size
            )

        if self.augment and random.random() < 0.5:
            hazy_image = TF.hflip(hazy_image)
            clear_image = TF.hflip(clear_image)

        # ToTensor converts RGB images to float tensors with values in [0, 1].
        hazy_tensor = TF.to_tensor(hazy_image)
        clear_tensor = TF.to_tensor(clear_image)

        return hazy_tensor, clear_tensor


def _seed_worker(worker_id: int) -> None:
    """Seed Python's random module separately in each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


def create_dataloaders(
    dataset_dir: str | Path,
    batch_size: int = 4,
    patch_size: int = 256,
    train_ratio: float = 0.82,
    val_ratio: float = 0.09,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders from NH-HAZE.

    Training uses random paired crops and horizontal-flip augmentation.
    Validation and testing keep the original image dimensions and use a
    batch size of one to avoid stacking differently sized images.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if patch_size <= 0:
        raise ValueError("patch_size must be greater than zero.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    pairs = discover_pairs(dataset_dir)
    train_pairs, val_pairs, test_pairs = split_pairs(
        pairs,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_dataset = PairedHazeDataset(
        train_pairs,
        patch_size=patch_size,
        augment=True,
    )
    val_dataset = PairedHazeDataset(val_pairs)
    test_dataset = PairedHazeDataset(test_pairs)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_options = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        **loader_options,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        **loader_options,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        **loader_options,
    )

    print(
        "NH-HAZE dataset loaded successfully:"
        f"\n  Total pairs: {len(pairs)}"
        f"\n  Training: {len(train_dataset)}"
        f"\n  Validation: {len(val_dataset)}"
        f"\n  Testing: {len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader
