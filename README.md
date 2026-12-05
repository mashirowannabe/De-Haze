# Dual-Attention U-Net for Non-Homogeneous Image Dehazing

Prototype research project for:

**Pengembangan Model Dual-Attention U-Net Berbasis Atmospheric Scattering Physical Prior untuk Penghilangan Kabut Tidak Merata pada Citra Luar Ruangan**

The project explores a U-Net image restoration backbone with CBAM (Channel Attention + Spatial Attention) and an atmospheric scattering physical prior. The initial benchmark is NH-HAZE.

## Project status

The repository is being developed incrementally. The paired NH-HAZE loader is implemented; model architecture, training, evaluation, and inference will follow.

## Planned components

- [x] NH-HAZE paired-image dataset loader and preprocessing
- [ ] U-Net backbone
- [ ] CBAM attention module
- [ ] Atmospheric scattering physical prior
- [ ] Integrated dehazing model
- [ ] Reconstruction and physical-consistency losses
- [ ] Training and validation pipeline
- [ ] PSNR and SSIM evaluation
- [ ] Image inference and result visualization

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

The default split uses a fixed random seed. With 55 pairs, the default 0.82/0.09/remainder ratios produce 45 training, 5 validation, and 5 test pairs. Splitting is performed on original image pairs before cropping to prevent patches from the same source image leaking across subsets. This is a prototype split and should be checked against the official benchmark protocol before reporting final research results.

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
├── models/                # U-Net, CBAM, physical prior, integrated model
├── utils/                 # Dataset loader, losses, metrics
├── checkpoints/           # Model weights; ignored by Git
├── outputs/               # Inference outputs and experiment results
├── train.py
├── evaluate.py
├── inference.py
├── config.py
├── requirements.txt
└── README.md
```

## Research and evaluation notes

The planned comparison is a U-Net baseline, U-Net + CBAM, and the proposed U-Net + CBAM + atmospheric scattering prior where feasible. Results will be reported from actual experiments; no PSNR, SSIM, or performance improvement is assumed in advance.

Primary metrics:
- PSNR
- SSIM

## License and citations

Check the NH-HAZE dataset terms on its official page before redistributing any dataset content. Cite the dataset and relevant methods in research reports.
