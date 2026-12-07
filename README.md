# Restoring degraded images before classification (ECE 253)

**Question:** if a photo is motion-blurred or taken in low light, does restoring it
*before* a pretrained ImageNet classifier bring the classifier's accuracy back?

The classifiers (ResNet-50 and ViT-B/16, torchvision ImageNet weights) are never
retrained. We degrade images synthetically, run them through restoration methods,
and compare accuracy with and without restoration. Images are degraded with motion
blur, low light, or both, at several strengths, on two datasets: 1,500 ImageNet
validation images (30 everyday object classes) and 100 photos we took ourselves.

- Motion blur: Moira Bohley
- Low light: Jesse Vernallis

The full method and results are in the project report. `docs/proposal_v3.pdf` is the
original proposal, and `docs/decisions.md` records design choices made along the way.

## Methods and where they live

| | Motion blur (`src/blur/`) | Low light (`src/lowlight/`) |
|---|---|---|
| Simple baseline | Unsharp masking: `unsharp.py` | Histogram equalization, gamma: `baselines.py` |
| Conventional | Blur-kernel estimate + Wiener / Richardson–Lucy deconvolution: `pipeline.py`, `wiener_rl.py`, `psf_estimate.py` | Multi-scale Retinex (MSRCR) + BM3D denoising: `pipeline.py`, `retinex.py`, `denoise.py` |
| Our change to it | Pick the deconvolution strength per image by lowest classifier entropy: `entropy_select.py` | Brightness set automatically from the image histogram, denoising strength from the estimated noise: `auto_exposure.py`, `denoise.py` |
| Learned | NAFNet: `nafnet_wrapper.py`, fine-tuning in `finetune_nafnet.py` | Zero-DCE: `zerodce_wrapper.py`, fine-tuning in `finetune_zerodce.py` |

Images with both problems: `src/composite/cascade.py` runs the two branches in either
order, optionally skipping a step when the image doesn't need it.

Shared code:

| Folder | Contents |
|---|---|
| `src/degrade/` | Synthetic degradations: linear motion blur, ImageNet-C motion blur, low light (Poisson + Gaussian noise) |
| `src/analyze/` | Image measurements: blur length and angle, brightness, noise level |
| `src/classify/` | The frozen classifiers |
| `src/common/` | Datasets, splits, metrics (accuracy, PSNR/SSIM, bootstrap confidence intervals), config loading, method registry |
| `src/common/experiment/` | The runner shared by experiments 01–04: load images → degrade → restore → classify → write CSVs |
| `third_party/` | Model code copied from the official NAFNet and Zero-DCE repositories (see its README) |

Each method in the results tables has a short name (e.g. `wiener_adapted`). The names and
settings are listed in the experiment configs (`configs/blur.yaml`, `configs/lowlight.yaml`,
`configs/composite.yaml`), and `src/common/methods.py` maps them to the code above.

## Repository layout

```
configs/       experiment settings (degradation levels, methods, paths)
data/          dataset manifests and split files; data/README.md says how to get the images
docs/          proposal and design decisions
experiments/   scripts that run the experiments (numbered 00–07, plus helpers)
scripts/       shell scripts that run a whole set of experiments
src/           all reusable code (see the tables above)
results/       per-image CSVs, summaries and plots from each run
reports/       tables and figures for the report
tests/         pytest tests (run on small generated images; no datasets needed)
third_party/   vendored NAFNet and Zero-DCE model code
```

## Data

The images are **not in this repository**, because they are too large. `data/README.md`
explains where each dataset goes:

- **ImageNet validation subset**: download ImageNet yourself, then
  `experiments/prepare_imagenet_subset.py` copies our 30 classes to
  `data/external/imagenet_val30/`.
- **Our photos**: the 100 photos are kept outside git. Unzip them to `data/raw/own/`.
  The list of photos, labels and folds is in `data/own_photos.csv`, which is in git.
- **Model weights** go in `third_party/weights/`; see `third_party/README.md`.

## Running

```bash
conda activate ece253          # Python 3.11
pip install -r requirements.txt
pytest -q                      # all tests (about 2 minutes)

# ImageNet experiments
python experiments/01_baseline_synthetic.py --config configs/baseline.yaml
python experiments/02_blur_methods.py       --config configs/blur.yaml --mode all
python experiments/03_lowlight_methods.py   --config configs/lowlight.yaml --mode all
python experiments/04_composite.py          --config configs/composite.yaml --mode all
python experiments/05_make_report_tables.py

# our photos (everything in one go; takes many hours on a laptop)
bash scripts/run_own_photos.sh
```

`--mode tune` picks parameters on the validation split and `--mode eval` runs on the test
split. Our own photos are only ever evaluated, never used for tuning.

| Script | What it does |
|---|---|
| `00_check_classes.py` | checks the class list against the classifier's class names |
| `01_baseline_synthetic.py` | accuracy with no restoration, at every degradation level |
| `02_blur_methods.py` / `03_lowlight_methods.py` | all blur / low-light methods |
| `04_composite.py` | images with both blur and low light |
| `05_make_report_tables.py` | comparison tables from the result CSVs |
| `06_make_figures.py` | example images with predictions |
| `07_own_vs_imagenet.py` | our photos next to the ImageNet results |
| `own_cv_finetune.py` | fine-tunes NAFNet / Zero-DCE on our photos (5-fold cross-validation) |
| `classifier_finetune/` | comparison baseline that retrains the classifier instead (kept separate) |

## Results

- `results/<experiment>/synthetic/`: `per_image.csv` (one row per image, degradation,
  method and classifier), `summary.csv`, accuracy-vs-severity plots. Folders ending in
  `_own` are our photos; `_mpc1` folders are quick sample runs (one image per class).
- `reports/tables_own/`: comparison tables for our photos and ImageNet side by side.
- `reports/figures/`: example images.
