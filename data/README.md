# Data

Nothing under `data/raw/` or `data/external/` is committed. Split files in
`data/splits/` **are** committed.

## Our photos — `data/raw/` (Stage 3)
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
python experiments/make_splits.py --artifact imagenet --root data/external/imagenet_val30
```

## Optional restoration-quality sets (Stage 2)
- **GoPro** (blur, no class labels): `data/external/GoPro/test/{input,target}/...`
- **LOL** (low light, no class labels): `data/external/LOL/eval15/{low,high}/...`
- **ExDark** (optional; 12 classes need a class → set-of-ImageNet-indices mapping;
  report it separately).
These are used only for PSNR/SSIM checks. Loaders are written in Stage 2, once the
sets are placed.
