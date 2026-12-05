# Dual-Attention U-Net for Non-Homogeneous Image Dehazing

Prototype research project for:

**Pengembangan Model Dual-Attention U-Net Berbasis Atmospheric Scattering Physical Prior untuk Penghilangan Kabut Tidak Merata pada Citra Luar Ruangan**

The project explores a U-Net image restoration backbone with CBAM (Channel Attention + Spatial Attention) and an atmospheric scattering physical prior. The initial benchmark is NH-HAZE.

## Project status

This repository currently contains the initial project scaffold. Model implementation, training, evaluation, and inference will be added incrementally and validated as they are developed.

## Planned components

- [ ] NH-HAZE paired-image dataset loader and preprocessing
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

Extract the dataset locally. Do **not** commit the dataset images to this repository. Place the paired files in the following local structure (the exact loader conventions will be documented when the dataset module is implemented):

```text
dataset/
├── train/
│   ├── hazy/
│   └── clear/
├── val/
│   ├── hazy/
│   └── clear/
└── test/
    ├── hazy/
    └── clear/
```

Keep each original hazy/clear pair together when splitting the dataset. Do not randomly distribute crops from the same original image across training, validation, and test sets.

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

The prototype will compare a U-Net baseline, U-Net + CBAM, and the proposed U-Net + CBAM + atmospheric scattering prior where feasible. Results will be reported from actual experiments; no PSNR, SSIM, or performance improvement is assumed in advance.

Primary metrics:
- PSNR
- SSIM

## License and citations

Check the NH-HAZE dataset terms on its official page before redistributing any dataset content. Cite the dataset and relevant methods in research reports.
