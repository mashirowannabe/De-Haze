"""Central configuration for the dehazing prototype."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
NH_HAZE_DIR = DATASET_ROOT / "NH-HAZE"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Initial experiment defaults; these are starting points, not tuned values.
IMAGE_SIZE = 256
BATCH_SIZE = 4
BASE_CHANNELS = 32
LEARNING_RATE = 1e-4
EPOCHS = 50
RANDOM_SEED = 42

# Physical-prior and regularization settings.
MIN_TRANSMISSION = 0.05
PHYSICAL_LOSS_WEIGHT = 0.1
TRANSMISSION_TV_WEIGHT = 0.01
GRADIENT_LOSS_WEIGHT = 0.1

# Tile-based validation/inference settings for large source images.
TILE_SIZE = 256
TILE_OVERLAP = 32
