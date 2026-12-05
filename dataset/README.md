# Local NH-HAZE dataset

Download NH-HAZE from the official source:

https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/

Place the extracted image files in this folder. The expected naming convention is:

```text
NH-HAZE/
├── 01_hazy.png
├── 01_GT.png
├── 02_hazy.png
├── 02_GT.png
└── ...
```

Each `<id>_hazy.png` file is paired with the matching `<id>_GT.png` ground-truth image. Keep filenames unchanged.

The dataset images are intentionally not tracked by Git. The root `.gitignore`
excludes the `dataset/` directory to avoid accidentally committing research images.

The loader splits original image pairs into training, validation, and test subsets
before applying random training crops. Do not manually distribute crops from the
same original image across different subsets.
