# Local NH-HAZE dataset

Download NH-HAZE from the official source:

https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/

The dataset itself is intentionally not tracked by Git. The root `.gitignore`
excludes the `dataset/` directory to avoid accidentally committing the
research images.

Once downloaded, the expected working layout will be:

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

Keep original paired images in the same split. Dataset file naming and
pair-matching rules will be confirmed when implementing the loader.
