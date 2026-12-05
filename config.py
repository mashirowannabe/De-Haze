"""Central configuration for the dehazing prototype.

Dataset paths and experiment settings will be finalized alongside the
dataset loader and training implementation.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Initial experiment defaults; these are starting points, not tuned values.
IMAGE_SIZE = 256
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
EPOCHS = 50
RANDOM_SEED = 42

# Physical-prior numerical stability.
MIN_TRANSMISSION = 0.05
PHYSICAL_LOSS_WEIGHT = 0.1
