# Dual-Attention U-Net for Non-Homogeneous Image Dehazing

Prototype research project for:

**Pengembangan Model Dual-Attention U-Net Berbasis Atmospheric Scattering Physical Prior untuk Penghilangan Kabut Tidak Merata pada Citra Luar Ruangan**

The project explores a U-Net image-restoration backbone with CBAM (Channel Attention + Spatial Attention) and an atmospheric scattering physical prior. The initial benchmark is NH-HAZE.

## Project status

The NH-HAZE paired-image loader and the U-Net + CBAM model components are implemented. The physical-prior module, integrated model, training, evaluation, and command-line inference will be added incrementally.

## Implementation checklist

- [x] NH-HAZE paired-image dataset loader and preprocessing
- [x] U-Net backbone
- [x] CBAM channel and spatial attention
- [ ] Atmospheric scattering physical prior
- [ ] Integrated dehazing model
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

## Model: U-Net + CBAM

The current model implementation is located in:

- `models/cbam.py`: Channel Attention, Spatial Attention, and the combined CBAM module.
- `models/unet.py`: Four-level U-Net with CBAM applied to encoder, bottleneck, and decoder feature maps.

The U-Net exposes:
- `forward_features(x)`: final decoder feature map, for reuse by the integrated physical-prior model.
- `forward(x)`: RGB reconstruction in the [0, 1] range.

### Model smoke test

Run from the repository root after pulling the latest changes:

```powershell
python -c "import torch; from models import UNetCBAM; model = UNetCBAM(); x = torch.rand(1, 3, 256, 256); y = model(x); print('Input:', x.shape); print('Output:', y.shape); print('Output range:', y.min().item(), y.max().item()); print('Feature map:', model.forward_features(x).shape)"
```

Expected shapes:

```text
Input:       torch.Size([1, 3, 256, 256])
Output:      torch.Size([1, 3, 256, 256])
Feature map: torch.Size([1, 32, 256, 256])
```

The exact output values depend on the model's random initial weights. This smoke test verifies tensor dimensions and the forward pass; it does not measure dehazing quality.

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
│   └── dehazing_model.py  # planned
├── utils/
│   ├── dataset_loader.py
│   ├── losses.py           # planned
│   └── metrics.py          # planned
├── checkpoints/            # Model weights; ignored by Git
├── outputs/                # Inference outputs; ignored by Git
├── train.py                # planned
├── evaluate.py             # planned
├── inference.py            # planned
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
