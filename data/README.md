# Data

Nothing under `data/raw/` or `data/external/` is committed. Split files in
`data/splits/` **are** committed.

## Our photos as collected — `data/Ece253_dataset.xlsx` → `data/raw/own/` (Stage 3, used)
What we actually collected (2026-12-02): **100 single photos, 32 classes**, in a
spreadsheet with the picture in column A and its label in words in column B. They are
mostly sharp and well lit; there are no degraded captures and no `meta.json`. So they are
used as **clean inputs** and get the same synthetic degradations as Stage 2 (see
`docs/decisions.md`, "Stage 3 redesign").
```
python experiments/import_own_photos.py --xlsx data/Ece253_dataset.xlsx
```
- Writes `data/raw/own/<class_folder>/r<row>.<ext>` (original bytes; not committed) and the
  manifest `data/own_photos.csv` (**committed**): row, image_id, file, label_raw,
  class_name, folder, imagenet_idx, scene_id, fold, width, height.
- The photos are too large for git. They are shared as a zip (`own.zip`, about 38 MB):
  unzip it in `data/raw/` so the files land in `data/raw/own/<class_folder>/`, which is
  where `data/own_photos.csv` points. The import above only has to be run again if the
  spreadsheet changes.
- Labels are mapped to ImageNet classes by `configs/own_classes.yaml` (aliases fix typos
  such as "ubrella", "streets sign", "back pack"). An unknown label stops the import.
- `scene_id`: consecutive rows with the same class are one scene (76 scenes). `fold`:
  5 cross-validation folds by scene (20 photos each), used only for the fine-tuned learned
  methods. The manifest is not overwritten without `--force` (folds must stay fixed).
- The spreadsheet itself (`data/*.xlsx`, 37 MB) is not committed.

## Our photos as originally planned — `data/raw/<artifact>/` (not collected)
The layout below is the proposal's capture protocol. The code for it is kept and tested,
but we did not collect such scenes.
```
data/raw/<artifact>/<class_folder>/<scene_id>/
    ref.jpg            sharp, well-lit tripod reference
    lv1.jpg lv2.jpg lv3.jpg   degraded captures, lv1 = mildest   (composite: lv1 at least)
    meta.json          {"device", "shutter", "iso", "lux", "handheld", "date"}  (+ anything else)
```
- `artifact` is `blur`, `lowlight` or `composite`. `class_folder` is the `folder` field
  in `configs/classes.yaml` (e.g. `coffee_mug`, `computer_mouse`).
- Blur: lv1/lv2/lv3 = 1/30, 1/15, 1/8 s, hand-held. Low light: about 50 / 20 / 5 lux,
  ISO 800–6400, tripod (assumed pixel-aligned with `ref`).
- Any common image extension works. EXIF orientation is applied when loading.
- Check the tree first: `python experiments/check_raw_data.py --root data/raw`
- Then make the splits:
  `python experiments/make_splits.py --artifact blur --root data/raw` (repeat for
  `lowlight` and `composite`).

## ImageNet validation subset — `data/external/imagenet_val30/` (Stage 2)
ImageNet has to be downloaded by you under its license (image-net.org, or the Kaggle
"ImageNet Object Localization Challenge"). Only the validation set is needed
(about 6.4 GB). We use the 50 val images of each of our 30 classes, 1500 images in total.
```
# wnid-folder layout (val/n01440764/...):
python experiments/prepare_imagenet_subset.py --val-dir /path/to/val --synset-mapping LOC_synset_mapping.txt
# Kaggle flat layout:
python experiments/prepare_imagenet_subset.py --val-dir /path/to/ILSVRC/Data/CLS-LOC/val \
    --solution-csv LOC_val_solution.csv --synset-mapping LOC_synset_mapping.txt
# class-index layout (1000 folders named 00000 ... 00999, e.g. a Kaggle copy): detected automatically
python experiments/prepare_imagenet_subset.py --val-dir /path/to/val
# the split files are already committed; only rebuild them for a new subset
python experiments/make_splits.py --artifact imagenet --root data/external/imagenet_val30
```

## Optional restoration-quality sets (Stage 2)
- **GoPro** (blur, no class labels): `data/external/GoPro/test/{input,target}/...`
- **LOL** (low light, no class labels): `data/external/LOL/eval15/{low,high}/...`
- **ExDark** (optional; 12 classes need a class → set-of-ImageNet-indices mapping;
  report it separately).
These were planned for PSNR/SSIM checks only. They were not used, and no loaders
for them exist in the code.
