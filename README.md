# Dual-Attention U-Net for Non-Homogeneous Image Dehazing

Prototype research project for:

**Pengembangan Model Dual-Attention U-Net Berbasis Atmospheric Scattering Physical Prior untuk Penghilangan Kabut Tidak Merata pada Citra Luar Ruangan**

The project explores a U-Net image-restoration backbone with CBAM (Channel Attention + Spatial Attention) and an atmospheric scattering physical prior. The initial benchmark is NH-HAZE.

## Project status

The NH-HAZE paired-image loader, U-Net + CBAM architecture, atmospheric-scattering parameter estimator, and integrated Dual-Attention U-Net model are implemented. Training, evaluation, and command-line inference are still planned.

## Implementation checklist

- [x] NH-HAZE paired-image dataset loader and preprocessing
- [x] U-Net backbone
- [x] CBAM channel and spatial attention
- [x] Atmospheric scattering physical-prior module
- [x] Integrated dehazing model and residual refinement
- [ ] Reconstruction and physical-consistency losses
- [ ] Training and validation pipeline
- [ ] PSNR and SSIM evaluation
- [ ] Command-line image inference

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

## Model components

### U-Net + CBAM

- `models/cbam.py`: Channel Attention, Spatial Attention, and the combined CBAM module.
- `models/unet.py`: Four-level U-Net with CBAM applied to encoder, bottleneck, and decoder feature maps.

The U-Net exposes `forward_features(x)` to provide its final decoder feature map for the physical-prior module.

### Atmospheric scattering physical prior

- `models/physical_prior.py`: Predicts a spatial transmission map and a global RGB atmospheric-light estimate from U-Net features.
- The predicted parameters are used in the inverse atmospheric scattering equation:

```text
J(x) = (I(x) - A * (1 - t(x))) / max(t(x), t_min)
```

The module also implements the forward atmospheric scattering equation for a future physical-consistency loss. These parameters are trainable estimates, not accurate atmospheric measurements before model training and evaluation.

### Integrated model

- `models/dehazing_model.py`: Combines U-Net feature extraction, CBAM, atmospheric-scattering reconstruction, and a residual refinement head.
- The refinement head receives U-Net features, the original hazy input, and the initial physical reconstruction. It predicts a residual correction.
- The model returns a dictionary containing `dehazed_image`, `physical_image`, `residual`, `transmission`, and `atmospheric_light`.

### Integrated-model smoke test

Run from the repository root after pulling the latest changes:

```powershell
python -c "import torch; from models import DualAttentionUNet; model = DualAttentionUNet(); x = torch.rand(1, 3, 256, 256); result = model(x); print('Dehazed:', result['dehazed_image'].shape); print('Physical:', result['physical_image'].shape); print('Transmission:', result['transmission'].shape); print('Atmospheric light:', result['atmospheric_light'].shape)"
```

Expected shapes:

```text
Dehazed:            torch.Size([1, 3, 256, 256])
Physical:           torch.Size([1, 3, 256, 256])
Transmission:       torch.Size([1, 1, 256, 256])
Atmospheric light:  torch.Size([1, 3, 1, 1])
```

This smoke test checks tensor dimensions and the forward pass only. It does not measure dehazing quality.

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
│   ├── losses.py           # planned
│   └── metrics.py          # planned
├── checkpoints/            # Model weights; ignored by Git
├── outputs/                # Inference outputs; ignored by Git
├── train.py                # planned
├── evaluate.py             # planned
├── inference.py             # planned
├── config.py
└── requirements.txt
```

## Research and evaluation notes

The planned comparison is a U-Net baseline, U-Net + CBAM, and the proposed U-Net + CBAM + atmospheric scattering prior where feasible. Results will be reported from actual experiments; no PSNR, SSIM, or performance improvement is assumed in advance.

Primary metrics:
- PSNR
- SSIM

## License and citations

Check the NH-HAZE dataset terms on its official page before redistributing any dataset content. Cite the dataset and relevant methods in research reports.
