# Jigsaw AI

Train a model to reconstruct a 3×3 image puzzle from nine shuffled tiles. Labels are destination indices in shuffled-input order: `0` is top-left, then row-major through `8` at bottom-right.

## Setup

Use Python 3.10 or later. Install the project and development dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The default backbone downloads pretrained weights through `timm`/Hugging Face on first use. Check each checkpoint's model card and license before distributing derived artifacts.

## Dataset

The Oxford-IIIT Pet images were downloaded from the [official dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/). The page states CC BY-SA 4.0 for the dataset and notes that original image copyrights remain with their owners. See [dataset provenance](docs/dataset-provenance.md). The archive is kept under ignored `data/raw/`; it is not included in Git.

Prepare the source-level split manifest:

```powershell
jigsaw-ai prepare-data --data-root data/raw/oxford-iiit-pet/images --manifest data/splits.json --seed 41
```

Each source image is split before puzzles are generated. Exact duplicate files are deduplicated by SHA-256. The baseline image policy resizes each source to a square of side `3 * tile_size`, then crops nine exact tiles. This can distort non-square images and is configurable in code.

## Smoke test and training

First validate the pipeline with the lightweight ResNet-18 baseline and a tiny subset, then use `configs/default.yaml` for the ConvNeXt-Tiny main candidate. Edit configuration values for tile size and available resources. For example:

```powershell
jigsaw-ai smoke --config configs/resnet18-baseline.yaml
jigsaw-ai train --config configs/resnet18-baseline.yaml --tiny-overfit 32 --set training.epochs=20
jigsaw-ai train --config configs/default.yaml
```

The ViT-Small DINOv3 comparison is available by changing the model identifier and tile size in a separate config. The trainer keeps only resumable `last.pt` and validation-best `best.pt` checkpoints by default (no full-size copy for every epoch). It saves `last.pt` every configured checkpoint interval, on early stop, and at the final epoch. In Colab, the notebook stores these checkpoints and reports in Drive.

## Colab

Open `notebooks/jigsaw_colab.ipynb` in Colab. It delegates model/data/training behavior to this package, keeps the downloaded dataset on Colab's temporary `/content` disk, and persists the split manifest, checkpoints, reports, and exports to Drive. Colab runtime storage and accelerator availability vary, and runtime-local data is downloaded again after a VM reset.

## Tests

```powershell
python -m pytest
```
