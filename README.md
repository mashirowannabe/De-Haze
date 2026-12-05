# Dual-Attention U-Net for Non-Homogeneous Image Dehazing

Prototype research project for:

**Pengembangan Model Dual-Attention U-Net Berbasis Atmospheric Scattering Physical Prior untuk Penghilangan Kabut Tidak Merata pada Citra Luar Ruangan**

The project explores a U-Net image-restoration backbone with CBAM (Channel Attention + Spatial Attention) and an atmospheric scattering physical prior. The initial benchmark is NH-HAZE.

## Project status

The NH-HAZE paired-image loader, U-Net + CBAM architecture, atmospheric-scattering physical prior, integrated dehazing model, loss functions, image metrics, tiled validation, and initial training pipeline are implemented. The initial training pipeline and command-line inference are implemented. The initial 50-epoch experiment has been completed. Held-out test-set evaluation should be run before drawing conclusions about dehazing performance.

## Implementation checklist

- [x] NH-HAZE paired-image dataset loader and preprocessing
- [x] U-Net backbone
- [x] CBAM channel and spatial attention
- [x] Atmospheric scattering physical-prior module
- [x] Integrated dehazing model and residual refinement
- [x] Reconstruction and physical-consistency losses
- [x] Training and validation pipeline
- [x] PSNR and SSIM evaluation
- [x] Initial 50-epoch training run completed; test-set evaluation pending
- [x] Command-line image inference

## Dataset

Download NH-HAZE from the [official dataset page](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/).

Place the extracted image files in `dataset/NH-HAZE/`. The loader expects paired filenames using this convention:

```text
De-Haze/
└── dataset/
    └── NH-HAZE/
        ├── 01_hazy.png
        ├── 01_GT.png
        ├── 02_hazy.png
        ├── 02_GT.png
        └── ...
```

The `_hazy.png` file is the input image and the matching `_GT.png` file is its clear ground truth. The loader discovers pairs automatically using the shared image identifier. Keep the original filenames unchanged.

**Do not commit the dataset images to GitHub.** The `dataset/` directory is excluded by `.gitignore`.

The default split uses a fixed random seed. With 55 pairs, the default ratios produce 45 training, 5 validation, and 5 test pairs. Splitting is performed on original image pairs before cropping to prevent patches from the same source image leaking across subsets. This is a prototype split and should be checked against the official benchmark protocol before reporting final research results.

## Dataset loader usage

From the repository root:

```python
from config import NH_HAZE_DIR
from utils.dataset_loader import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(
    dataset_dir=NH_HAZE_DIR,
    batch_size=4,
    patch_size=256,
    seed=42,
)

hazy_batch, clear_batch = next(iter(train_loader))
print(hazy_batch.shape, clear_batch.shape)
```

Training batches contain paired RGB tensors in the range [0, 1]. Validation and test loaders return full-resolution pairs with batch size 1.

## Model architecture

### U-Net + CBAM

- `models/cbam.py`: Channel Attention, Spatial Attention, and the combined CBAM module.
- `models/unet.py`: Four-level U-Net with CBAM applied to encoder, bottleneck, and decoder feature maps.

### Atmospheric scattering physical prior

- `models/physical_prior.py`: Predicts a spatial transmission map and a global RGB atmospheric-light estimate from U-Net features.
- The predicted parameters are used in the inverse atmospheric scattering equation:

```text
J(x) = (I(x) - A * (1 - t(x))) / max(t(x), t_min)
```

- The module also implements the forward scattering equation for physical-consistency training.
- Parameter estimates are trainable predictions, not accurate atmospheric measurements before training.

### Integrated dehazing model

- `models/dehazing_model.py` combines U-Net feature extraction, CBAM, physical reconstruction, and a residual refinement head.
- The refinement head receives U-Net features, the original hazy image, and the initial physical reconstruction. It predicts a correction added to the physical estimate.
- The model returns `dehazed_image`, `physical_image`, `residual`, `transmission`, and `atmospheric_light`.

## Training

The initial training pipeline is implemented in `train.py`.

Run from the repository root with the virtual environment active:

```powershell
python train.py
```

Optional example with explicit settings:

```powershell
python train.py --epochs 50 --batch-size 4 --patch-size 256 --device auto
```

The `auto` device option selects CUDA when available, otherwise CPU. The default `num_workers=0` is chosen to work reliably with Windows.

Training objective:

```text
L_total = L_reconstruction
        + lambda_physical * L_physical_consistency
        + lambda_tv * L_transmission_TV
        + lambda_gradient * L_gradient
```

- Reconstruction loss: L1 difference between the predicted dehazed image and the clear ground truth.
- Physical-consistency loss: L1 difference between the hazy input and the hazy image reconstructed from the model's output, transmission map, and atmospheric-light estimate.
- Transmission TV: a low-weight spatial regularizer that discourages noisy pixel-to-pixel changes without forcing a globally uniform transmission map.
- Sobel-gradient consistency: compares horizontal and vertical image gradients with the clear ground truth, encouraging edge locations and strengths to match the reference. This is being tested as an experimental loss to reduce unsupported outlines; its benefit must be confirmed by validation and held-out testing.

The initial loss weights and training settings in `config.py` are starting values for experimentation, not tuned or validated optimal values. The default gradient loss weight is 0.1.

During validation, full-resolution images are processed in overlapping tiles to reduce GPU memory usage. PSNR and SSIM are calculated against the corresponding clear ground-truth images.

### Isolated experiment runs

Use `--experiment-name` to save a new experiment without overwriting existing checkpoints or training history:

```powershell
python train.py --epochs 50 --batch-size 2 --device cuda --gradient-weight 0.1 --experiment-name experiment_02
```

This creates `checkpoints/experiment_02/` and `outputs/experiment_02/`. The original Experiment 01 files remain in their existing locations.

Evaluate the new checkpoint with:

```powershell
python evaluate.py --device cuda --checkpoint checkpoints/experiment_02/best_model.pth --output-dir outputs/experiment_02/test_predictions
```

Run inference with that checkpoint using:

```powershell
python inference.py --input dataset/NH-HAZE/02_hazy.png --checkpoint checkpoints/experiment_02/best_model.pth --output outputs/experiment_02/02_dehazed.png --device cuda
```

Training produces local files:

```text
checkpoints/
├── best_model.pth
└── last_checkpoint.pth

outputs/
└── training_history.csv
```

These checkpoints and outputs are excluded from Git by `.gitignore`.

If CUDA runs out of memory, reduce the batch size, for example:

```powershell
python train.py --batch-size 2
```

If the dataset, loss, or training process reports an error, stop and inspect it before treating the experiment as successful.

## Held-out test evaluation

After training, evaluate the best validation checkpoint on the held-out test split:

```powershell
python evaluate.py --device auto
```

The script recreates the same deterministic image-level split used during training. It reports per-image and mean PSNR/SSIM for both the original hazy inputs and dehazed predictions, including metric deltas. It also saves dehazed images and side-by-side comparison triptychs (hazy | prediction | ground truth).

Default outputs:

```text
outputs/test_predictions/
├── test_metrics.csv
├── dehazed/
└── comparisons/
```

Do not tune hyperparameters using the test results. Use validation results for model selection, and reserve the test split for final reporting.

## Residual-strength sweep

To compare the physical reconstruction and different residual contributions without retraining, run:

```powershell
python residual_sweep.py --input dataset/NH-HAZE/02_hazy.png --checkpoint checkpoints/experiment_02/best_model.pth --output-dir outputs/experiment_02/residual_sweep --device cuda
```

The default scales are 0%, 25%, 50%, 75%, and 100%. The script performs one tiled model pass, blends each scaled output, and saves individual PNGs plus a contact sheet. A scale of 0% uses only the physical reconstruction; 100% matches the model's normal residual contribution.

This is an inference-time diagnostic, not a retrained model or a new performance result. Choose any preferred scale using validation images only; keep the held-out test split for final evaluation.

## Intermediate-output diagnostics

To inspect where visual artifacts enter the model, run:

```powershell
python diagnose.py --input dataset/NH-HAZE/02_hazy.png --checkpoint checkpoints/experiment_02/best_model.pth --output-dir outputs/experiment_02/diagnostics --device cuda
```

The diagnostic script saves the physical reconstruction, final dehazed output, transmission map, residual-magnitude visualization, raw residual tensor, and estimated RGB atmospheric light. If halo artifacts are already visible in `physical_reconstruction.png`, investigate transmission and atmospheric-light estimation. If the physical reconstruction is comparatively clean but `final_dehazed.png` introduces outlines, investigate the residual refinement branch.

The residual-magnitude image is normalized for visualization only; it is not a calibrated physical measurement.

## Command-line inference

After training has produced `checkpoints/best_model.pth`, run:

```powershell
python inference.py --input path/to/hazy_image.jpg
```

By default, the result is written to `outputs/<input_name>_dehazed.png`.

Optional arguments:

```powershell
python inference.py --input path/to/hazy_image.jpg --output outputs/result.png --device auto
```

For large source images, inference uses overlapping tiles and blends their predictions to reduce visible seams and memory usage. The default tile size is 256 pixels with 32 pixels of overlap. Adjust these settings with `--tile-size` and `--tile-overlap` when needed.

The checkpoint must have been generated by this project's `train.py`. Inference uses the architecture settings stored in the checkpoint.

The model must be trained before its predictions can be treated as meaningful dehazing results. A successful forward pass with random weights does not demonstrate image-restoration performance.

## Evaluation notes

The planned comparison is a U-Net baseline, U-Net + CBAM, and the proposed U-Net + CBAM + atmospheric scattering prior where feasible. Results must be reported from actual experiments; no PSNR, SSIM, or performance improvement is assumed in advance.

Primary metrics:
- PSNR
- SSIM

## Repository layout

```text
De-Haze/
├── dataset/               # Local dataset; ignored by Git
├── models/
│   ├── cbam.py
│   ├── unet.py
│   ├── physical_prior.py
│   └── dehazing_model.py
├── utils/
│   ├── dataset_loader.py
│   ├── losses.py
│   ├── metrics.py
│   └── tiling.py
├── checkpoints/            # Model weights; ignored by Git
├── outputs/                # Training logs and inference outputs; ignored by Git
├── train.py
├── evaluate.py              # planned
├── inference.py             # planned
├── config.py
└── requirements.txt
```

## Environment

Recommended:
- Python 3.10 or 3.11
- PyTorch
- torchvision
- NumPy
- Pillow
- Matplotlib
- tqdm
- scikit-image

Install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

For GPU support, install the PyTorch build appropriate for your OS and CUDA version using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## License and citations

Check the NH-HAZE dataset terms on its official page before redistributing any dataset content. Cite the dataset and relevant methods in research reports.
