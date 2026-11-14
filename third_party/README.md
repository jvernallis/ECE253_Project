# Third-party code

Only the files needed for inference and fine-tuning are vendored; the full
BasicSR training framework is **not** installed. Commits are pinned in
`versions.yaml` (and logged with every result).

## NAFNet — `third_party/nafnet/`
- Source: https://github.com/megvii-research/NAFNet @ `2b4af71ebe098a92a75910c233a3965a3e93ede4`
- License: MIT (`nafnet/LICENSE`, copied from the repo).
- Files:
  - `NAFNet_arch.py` — `basicsr/models/archs/NAFNet_arch.py`; only the imports were
    changed to relative imports.
  - `local_arch.py` — `basicsr/models/archs/local_arch.py`; unmodified (TLC test-time
    local statistics used by `NAFNetLocal`).
  - `arch_util.py` — excerpt of `basicsr/models/archs/arch_util.py` (`LayerNormFunction`,
    `LayerNorm2d` only). One change: `ctx.saved_variables` → `ctx.saved_tensors` in the
    backward pass, because recent PyTorch removed `saved_variables` (needed for fine-tuning).
- GoPro config used (from `options/test/GoPro/NAFNet-width64.yml`): `NAFNetLocal`,
  width 64, `enc_blk_nums [1,1,1,28]`, `middle_blk_num 1`, `dec_blk_nums [1,1,1,1]`,
  train_size 256 (TLC). Input/output: RGB in [0, 1], network adds a residual to its input.

### Weights
`NAFNet-GoPro-width64.pth` is hosted on Google Drive / Baidu (link from the repo's
`docs/GoPro.md`): https://drive.google.com/file/d/1S0PVRbyTakYY9a82kujgZLbMihfNBLfC/view
- Location: **`third_party/weights/nafnet/NAFNet-GoPro-width64.pth`** (272 MB,
  sha256 in `versions.yaml`). On 2026-11-13 it downloaded with
  `curl -L "https://drive.usercontent.google.com/download?id=1S0PVRbyTakYY9a82kujgZLbMihfNBLfC&export=download&confirm=t"`;
  if that stops working, download it in a browser and place it there.
- The checkpoint stores the state dict under the key `params`; it loads with
  `strict=True` into the GoPro width-64 config.
Tests that need it are marked `@pytest.mark.weights(model="nafnet")` and are skipped
until the file exists. Do not substitute other weights.

## Zero-DCE — `third_party/zerodce/`
- Source: https://github.com/Li-Chongyi/Zero-DCE @ `e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd`
- License: the repo has no LICENSE file; its README states "for non-commercial use only …
  available for academic research purpose only. Under Attribution-NonCommercial 4.0
  International License." Our use (a course project) is academic and non-commercial.
- Files:
  - `model.py` — `Zero-DCE_code/model.py` (`enhance_net_nopool`), unmodified.
  - `Myloss.py` — `Zero-DCE_code/Myloss.py`. Change: hard-coded `.cuda()` tensors replaced
    with tensors created on the input's device, so the losses run on CPU/MPS/CUDA.
    Loss definitions and constants are unchanged.
- Weights: `Zero-DCE_code/snapshots/Epoch99.pth` from the same commit, copied to
  `third_party/weights/zerodce/Epoch99.pth` (not committed; sha256 in `versions.yaml`).
- Official training recipe (from `lowlight_train.py`), reproduced in
  `src/lowlight/finetune_zerodce.py`: loss = 200·TV(A) + spa + 5·color + 10·exp(E=0.6,
  16×16 patches); Adam lr 1e-4, weight decay 1e-4, grad-norm clip 0.1; 256×256 inputs in [0, 1].
