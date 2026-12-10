# Design decisions and open questions

Decisions made while building Stage 1 that the proposal does not pin down.
Each entry says what was chosen, why, and whether it is still open.

## DECIDED (2026-12-02) — Stage 3 redesign: our photos as clean inputs, synthetic degradations
Agreed by both members (Moira and Jesse) on 2026-12-02.

**What we planned vs. what we collected.** The proposal's Stage 3 assumed about 150
scenes per member in the same 30 classes, each with a tripod reference plus three real
degraded captures (`lv1`–`lv3`) and a `meta.json`. What we have is one spreadsheet
(`data/Ece253_dataset.xlsx`) with **100 single photos in 32 classes**, mostly sharp and well
lit, one photo per row, label in words. Only 15 of the 32 classes are in
`configs/classes.yaml`; 13 classes have a single photo. So real-pair registration,
real-pair PSNR and real degraded captures are not possible.

**What we do instead.**
1. **Photos are clean inputs** and get exactly the Stage 2 synthetic degradations (Eq. 5
   blur over the L grid, ImageNet-C motion blur 1–5, Eq. 6 low light 1–5, the composite),
   same seeds and grids. Rows are `source=synthetic` (Hard rule 5) with a new column
   `dataset=own_photos` (Stage 2 is `imagenet_val30`). The question this answers is whether
   the methods and parameters chosen on ImageNet carry over to photos we took ourselves
   (cluttered campus scenes, phone camera, unusual framings). It does **not** test real
   degradations; the report must say so plainly and not call this "real data".
2. **Class mapping** (`configs/own_classes.yaml`, checked against torchvision in
   `tests/test_own_photos.py`): every label maps to its exact ImageNet class.
   - `accept` sets only for labels broader than any single ImageNet class: **chair**
     (folding / rocking / barber chair, throne), **clock** (analog / wall clock), **phone**
     (cellular / dial telephone, pay-phone). Same rule CLAUDE.md allows for ExDark.
   - Everything else is **strict**, as in `configs/classes.yaml` and the Stage 2 scoring:
     cup ≠ coffee mug, laptop ≠ notebook, monitor ≠ screen, bookcase ≠ library.
   - A secondary **lenient** top-1/top-5 (`correct_top1_lenient`) also accepts these close
     neighbors: cup↔coffee mug, laptop→notebook, monitor→screen/desktop computer/television,
     bookcase→library, water bottle→water jug/pop bottle, ballpoint→fountain pen,
     printer→photocopier, sports car→convertible, lampshade→table lamp. The list was fixed
     before any results were seen. Primary numbers are always the strict ones.
   - `aliases` fix spreadsheet spellings ("ubrella", "streets sign", "back pack",
     "bookshelf"→bookcase, "running shoes", "ball point pen", "mug"→coffee mug).
   - `prob_true` for a set label is the summed probability of the set.
3. **Scenes** = consecutive spreadsheet rows with the same class (e.g. rows 89–94 are six
   shots of one intersection): 76 scenes. Bootstrap CIs resample scenes. This is cautious
   (it may merge unrelated photos), which widens the CIs. Degradations are seeded per photo
   (`image_id`), not per scene.
4. **No tuning on our photos.** All 100 photos are test data (`split=test`). Parameters
   are the Stage 2 ImageNet-validation choices, read from `chosen_params_from` and logged
   in each run's `chosen_params.json` with their source file:
   - blur: `02_blur_classical` (unsharp 1.0/2.0, Wiener K 0.01, RL 30 iterations);
     `wiener_roi_fixed` K 0.001 from the sample run `02_blur_mpc1` (the full run did not tune it).
   - low light: `03_lowlight_classical` (gamma 0.6; MSRCR adapted target median 0.3,
     sigma factor 0.75).
   - composite gates: `04_composite_mpc1` (sample run; the only one with tuned gates).
   - The low-light ablations inherit `msrcr_adapted`'s tuned values
     (`chosen_params_share`), so each differs from it in one change only. **Stage 2's
     ablation rows did not do this** (they used the config default target median 0.45),
     so own-photo and ImageNet ablation rows are not directly comparable.
   - Dropped: the "re-tuned on our validation split" row. With about 20 validation photos
     it would be noise. Tune mode refuses to run on `source: own`.
5. **Working resolution 500 px long side** (not 1024). Our photos are 1536×2048; ImageNet
   val images are typically 500 px and Stage 2 ran them at native size. At 500 px the blur
   length L, the ImageNet-C kernels and the Eq. 6 noise have the same scale relative to the
   image (and to the classifier's 224 px crop) as in Stage 2. At 1024 px the same L would be
   about half as strong after the classifier's resize.
6. **Fine-tuned learned rows use 5-fold cross-validation by scene** (`fold` in
   `data/own_photos.csv`, 20 photos per fold, no scene split across folds; classes spread
   over folds where possible). For fold k, NAFNet and Zero-DCE are fine-tuned on the other
   80 photos only, and each photo is restored by its own fold's checkpoint
   (`weights_by_fold`; methods `nafnet_finetuned_cv`, `zerodce_finetuned_cv`). Every photo is
   therefore tested once by a model that never saw it.
   - Training data is synthetic (there are no real degraded captures): NAFNet on Eq. 5
     blurred / sharp patch pairs (L 5–40 px, same recipe as `src/blur/finetune_nafnet.py`);
     Zero-DCE on Eq. 6 versions of the training photos at all five levels (own noise
     stream), with its non-reference losses.
   - Zero-DCE exposure target E stays at 0.6 (no validation photos left to tune it).
   - Two very narrow photos (rows 9 and 10, about 144 px wide at 500 px) are too small for a
     256 px NAFNet patch plus blur margin. They are left out of NAFNet training only (logged
     per fold as `skipped_too_small`) and are still evaluated.
7. **Classifier-side fine-tuning baseline: not run on our photos** (agreed with Jesse). It
   answers a different question (retrain the classifier instead of restoring), it was only
   ever run as the Stage 2 sample, its checkpoints are not on this machine, and fully
   fine-tuning ResNet-50 / ViT-B/16 on an M1 is not worth one table row. Tables mark it
   "excluded"; the report must say it was left out and why.
8. **Added metrics**, because clean accuracy on our photos is expected to be lower than on
   ImageNet and a photo the classifier gets wrong when clean cannot be fixed by restoration
   (`summary_vs_clean.csv`, `experiments/07_own_vs_imagenet.py`):
   - `clean_top1`: top-1 on the clean photos (the ceiling);
   - `top1_rel_clean`: degraded top-1 / clean top-1 (scene-bootstrap CI);
   - `top1_on_clean_correct`: top-1 on photos the classifier gets right when clean, i.e.
     how much of what the degradation broke each method gets back.
9. **All ablations are run** on our photos (blur and low light), since nothing is tuned and
   the extra cost is compute only.
10. **Keep every photo.** Some are hard as labeled (row 18 "street sign" is mostly a blurred
   moving car; rows 9–10 "lampshade" are whole floor lamps; several "desk" photos are mostly
   chairs; rows 33 and 73 show the object small in the frame). No photo is dropped or swapped.
   With 13 single-photo classes, results are reported overall, not per class.

11. **Paired differences** (added 2026-12-04): claims that one method beats another use
   `<artifact>_paired_differences.csv` from `07_own_vs_imagenet.py`: A − B on the same photo,
   condition and classifier, scene-bootstrap CI, plus how many pairs each side wins. The
   per-method CIs in the comparison tables overlap too much to show this. The list of
   comparisons is fixed in `configs/own_vs_imagenet.yaml`.

**Run record (2026-12-03 to 2026-12-04, M1).** All of the above ran to completion
(`scripts/run_own_photos.sh` plus a one-off restart, see CLAUDE.md "Environment"). Row
counts match the design exactly (blur 27,600; low light 13,200; composite 6,400; no missing
methods). Training logs: `results/own_cv_finetune/`.

**Notes for reading the Stage 3 tables** (facts checked while reviewing the results, not
design choices):
- `wiener_oracle_psf_entropy` runs on Eq. 5 conditions only (it needs the true PSF), so its
  overall mean is over a different set of conditions from the other blur rows.
- **Learned composite cascades collapse** (order A 0.0%, order B about 4%, both classifiers;
  the Stage 2 ImageNet sample shows the same). The released GoPro NAFNet turns the
  brightened, very noisy composite images into a regular color grid (most predictions become
  "window screen"). The same output comes out on CPU and on MPS, so it is not a device bug;
  Zero-DCE brightens but does not denoise, and nothing in the learned cascade removes the
  amplified noise (the conventional cascades run BM3D first). Reported as a negative result.
- **ViT-B/16 collapses to "matchstick"** on very dark images (Eq. 6 levels 3–5) on both our
  photos and ImageNet, while ResNet-50 degrades gradually.
- **CV fine-tuning made Zero-DCE worse** on our photos (paired −3.6 pp ResNet, −7.2 pp ViT,
  CIs exclude 0), while CV fine-tuning helped NAFNet (+5.4 / +3.7 pp). Why is not tested;
  the training set was synthetic Eq. 6 at all five levels with E fixed at 0.6.

**Shared-code changes** (for Jesse): `src/common/classes.py` (accept / lenient / aliases),
`src/common/metrics.py` (label sets, lenient columns, `recovery_summary`,
`bootstrap_ratio_ci`), `src/common/experiment.py` (now the package `src/common/experiment/`;
`source: own`, `dataset` / `image_id` /
`fold` columns, `chosen_params_from`, `chosen_params_share`, `summary_vs_clean.csv`,
`only_sources`), `src/common/methods.py` (`weights_by_fold`), new `src/common/own_photos.py`.
`configs/blur.yaml` and `configs/lowlight.yaml` gain `*_finetuned_cv` methods that only run
on `source: own`; ImageNet runs are unchanged (ImageNet rows now also get the `dataset`,
`image_id` and `fold` columns, and seeds still come from the scene id there, since
`image_id == scene_id`).

## OPEN — Retinex scales "from the luminance histogram" (member B: Jesse to confirm)
CLAUDE.md asks to "set the Retinex scales and final gain/offset automatically from the
luminance histogram so the median luma reaches a configured target". Neither the
proposal nor CLAUDE.md says how the *scales* should depend on the histogram.

**Current default (agreed for now, 2026-11-13):**
- The **final gain/offset** come from the histogram: the offset puts the 1st percentile at
  black, and a gain found by bisection makes the median luma equal `target_median`
  (`src/lowlight/auto_exposure.py::gain_offset_map`, `RetinexParams(mapping="auto")`).
  `target_median` is tuned on validation for classification accuracy.
- The **scales** (15, 80, 250 px at a 1024-px long side) only scale with image resolution
  (`scale_rule: resolution`).
- An optional rule widens all scales for darker images,
  `scale_k = scale * (1 + histogram_k * dark_fraction)` with `dark_fraction` = share of
  pixels with luma < 0.1 (`scale_rule: histogram`, `histogram_k`). It is **off by default**
  (`histogram_k: 0`) and is a placeholder until Jesse picks a rule.

**To decide:** keep resolution-only scales, adopt the dark-fraction rule (and tune
`histogram_k` on validation), or define another histogram-driven rule.

## Unmodified vs. adapted rows
- **Blur, unmodified:** PSF estimated from a full-frame square crop; one fixed K / RL
  iteration count for all images (tuned on validation). **Adapted:** PSF from the most
  edge-rich ROI crop, plus per-image K / iterations by minimum classifier entropy.
- **Low light, unmodified:** MSRCR with a fixed final mapping (percentile stretch,
  black at 1%, white at 99%), no denoising. Jobson's canonical gain/offset (G=192,
  b=-30) depends on their exact log scaling of 8-bit data, so a percentile stretch is
  used as the fixed mapping instead. **Adapted:** σ-adaptive BM3D before Retinex +
  median-luma auto exposure.

## PSF estimator additions (found during Stage 1 testing)
The plain method (Radon transform of the Hann-windowed log spectrum, then stripe
spacing) failed on long blurs (L ≥ 35 px) in tests on skimage images. Two additions fix
this, and both stay within the proposal's method:
1. Laplacian pre-whitening plus Welch averaging of Hann-windowed sub-windows inside the
   crop. Without them, leakage from strong low frequencies and periodogram speckle
   fill in the dark stripes.
2. The angle is chosen by a joint (θ, L) matched filter around the top-3 Radon-variance
   peaks. The raw Radon variance also responds to the smooth sinc envelope, whose
   broad peak sat about 4–5° off for long blurs. A full 180° joint search was tried and
   rejected, because short-L templates correlate with image structure.

Known limitation: periodic textures (skimage "brick") still fail, consistent with
proposal Sec. 6. The estimator also always returns a best-matching L, even on sharp
images. The composite deblur gate therefore also requires a minimum matched-filter
score (`blur_min_score`).

## Entropy selection details
- Entropy is computed with the primary classifier (ResNet-50, `selection_classifier`).
  The same restored image then goes to every evaluated classifier, so ViT results test
  transfer of the choice.
- Guards: an `at_edge` flag (reported per image), exclusion of candidates with more than
  5% clipped pixels, and an optional identity candidate.

## Other choices
- ResNet-50 uses torchvision `IMAGENET1K_V2` weights; ViT-B/16 uses `IMAGENET1K_V1`.
  Both are configurable in `configs/paths.yaml`.
- Eq. 6 uses a photon scale Q = 2000 (logged in every row). The severity grids in
  `configs/degradations.yaml` are initial values, to be revisited after the Stage 2
  baseline curves.
- PSNR is capped at 100 dB for identical images (otherwise it is infinite and breaks the
  means).
- Unsharp masking is implemented directly with OpenCV. skimage 0.26's `unsharp_mask`
  gave outputs far from its documented formula in this environment.
- Richardson–Lucy starts from the observed image (the proposal's wording); skimage starts
  from a constant 0.5 image.
- Classifier-side baseline: the full network is fine-tuned (1000-way head kept),
  AdamW lr 1e-4, 3 epochs, on degraded images of the adaptation split
  (`configs/classifier_finetune.yaml`).
