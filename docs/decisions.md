# Design decisions and open questions

Decisions made while building Stage 1 that the proposal does not pin down.
Each entry says what was chosen, why, and whether it is still open.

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
