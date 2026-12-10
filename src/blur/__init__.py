"""Member A (Moira): motion-blur restoration.

  unsharp.py          simple baseline: unsharp masking
  psf_estimate.py     blur-kernel (PSF) estimate as an array (wraps src/analyze/blur_psf.py)
  wiener_rl.py        Wiener (Eq. 1) and Richardson-Lucy (Eq. 2) deconvolution, edge tapering
  entropy_select.py   our modification: per-image K / iterations by lowest classifier entropy
                      (and the PSNR-chosen comparison)
  pipeline.py         conventional pipeline: estimate PSF -> deconvolve (fixed / entropy / PSNR)
  nafnet_wrapper.py   NAFNet inference (released GoPro weights or our fine-tuned ones)
  finetune_nafnet.py  NAFNet fine-tuning on (blurred, sharp) pairs
"""
