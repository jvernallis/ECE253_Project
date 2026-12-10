"""Method registry: build restoration callables from config entries.

Each entry is a dict with a unique `label` (the `method` column in results) and
a `type`. A method is called as  out, info = m(img, ctx)  where ctx may hold
  ref            : reference image (for PSNR-chosen selection; synthetic/aligned only)
  true_psf       : the known PSF (synthetic Eq. 5 only; oracle ablation)
  sel_classifier : frozen classifier used for entropy selection
  fold           : the image's cross-validation fold (own photos; -1 otherwise), used by
                   `weights_by_fold: "path/model_fold{fold}.pth"` entries

Types (one builder each, see BUILDERS):
  none       no processing
  unsharp    unsharp masking                         src/blur/unsharp.py
  deconv     PSF estimate + Wiener / RL              src/blur/pipeline.py
  nafnet     NAFNet deblurring                       src/blur/nafnet_wrapper.py
  histeq     histogram equalization                  src/lowlight/baselines.py
  gamma      fixed gamma                             src/lowlight/baselines.py
  auto_gain  gain to a target median luma            src/lowlight/auto_exposure.py
  retinex    (denoise +) MSRCR                       src/lowlight/pipeline.py
  zerodce    Zero-DCE enhancement                    src/lowlight/zerodce_wrapper.py
  cascade    enhance + deblur in a chosen order      src/composite/cascade.py
"""
from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from src.common.config import resolve_path

Method = Callable[[np.ndarray, dict], tuple[np.ndarray, dict]]


def _scalar_info(info: dict) -> dict:
    return {k: v for k, v in info.items() if isinstance(v, (int, float, str, np.integer, np.floating))}


def build_method(spec: dict, cache: dict | None = None, device: str = "auto") -> Method:
    """Callable for one config entry. `cache` shares loaded networks between entries."""
    cache = {} if cache is None else cache
    spec = copy.deepcopy(spec)
    if spec.get("weights_by_fold"):
        return _build_per_fold(spec, cache, device)
    t = spec.get("type", spec.get("label"))
    if t not in BUILDERS:
        raise ValueError(f"unknown method type {t!r} (label {spec.get('label')})")
    return BUILDERS[t](spec, cache, device)


def _build_per_fold(spec: dict, cache: dict, device: str) -> Method:
    """Cross-validated checkpoints (own photos): each image is restored by the model of
    its own fold, i.e. one that was fine-tuned without that image (ctx["fold"])."""
    pattern = spec.pop("weights_by_fold")
    built: dict[int, Method] = {}

    def _per_fold(img, ctx):
        f = ctx.get("fold", -1)
        if f is None or int(f) < 0:
            raise ValueError(f"{spec.get('label')}: per-fold weights need an image fold")
        f = int(f)
        if f not in built:
            w = pattern.format(fold=f)
            if not resolve_path(w).exists():
                raise FileNotFoundError(f"{spec.get('label')}: checkpoint {w} not found "
                                        f"(run experiments/own_cv_finetune.py)")
            # keep one fold model in memory (16 GB unified memory on the M1); a reload
            # happens at most once per photo, since all conditions of a photo share its fold
            for old in list(built):
                old_w = str(resolve_path(pattern.format(fold=old)))
                for k in [k for k in cache if isinstance(k, tuple) and len(k) > 1 and k[1] == old_w]:
                    del cache[k]
                del built[old]
            built[f] = build_method({**spec, "weights": w}, cache, device)
        out, info = built[f](img, ctx)
        return out, {**info, "fold": f}
    return _per_fold


# ------------------------------------------------------------------ blur
def _build_none(spec: dict, cache: dict, device: str) -> Method:
    return lambda img, ctx: (img, {})


def _build_unsharp(spec: dict, cache: dict, device: str) -> Method:
    from src.blur.unsharp import unsharp_mask
    r, a = spec.get("radius", 2.0), spec.get("amount", 1.0)
    return lambda img, ctx: (unsharp_mask(img, r, a), {"radius": r, "amount": a})


def _build_deconv(spec: dict, cache: dict, device: str) -> Method:
    from src.blur.pipeline import blur_conventional

    def _deconv(img, ctx):
        psf = ctx.get("true_psf") if spec.get("psf", "estimate") == "true" else ctx.get("psf")
        if spec.get("psf") == "true" and psf is None:
            raise ValueError(f"{spec['label']}: true PSF requested but not available")
        out, info = blur_conventional(
            img, spec.get("method", "wiener"), spec.get("selection", "fixed"),
            param=spec.get("param"), grid=spec.get("grid"),
            classifier=ctx.get("sel_classifier"), ref=ctx.get("ref"), psf=psf,
            psf_kwargs=spec.get("psf_kwargs"), include_identity=spec.get("include_identity", False),
            max_clip_frac=spec.get("max_clip_frac", 0.05))
        return out, _scalar_info(info)
    return _deconv


def _build_nafnet(spec: dict, cache: dict, device: str) -> Method:
    from src.blur.nafnet_wrapper import DEFAULT_WEIGHTS, NAFNetRestorer
    w = str(resolve_path(spec.get("weights", DEFAULT_WEIGHTS)))
    key = ("nafnet", w, spec.get("tile"))
    if key not in cache:
        cache[key] = NAFNetRestorer(w, device=device, tile=spec.get("tile"))
    r = cache[key]
    return lambda img, ctx: (r(img), {"weights": w.split("/")[-1]})


# ------------------------------------------------------------------ low light
def _build_zerodce(spec: dict, cache: dict, device: str) -> Method:
    from src.lowlight.zerodce_wrapper import DEFAULT_WEIGHTS, ZeroDCERestorer
    w = str(resolve_path(spec.get("weights", DEFAULT_WEIGHTS)))
    key = ("zerodce", w)
    if key not in cache:
        cache[key] = ZeroDCERestorer(w, device=device)
    r = cache[key]
    return lambda img, ctx: (r(img), {"weights": w.split("/")[-1]})


def _build_histeq(spec: dict, cache: dict, device: str) -> Method:
    from src.lowlight.baselines import hist_eq_luma
    return lambda img, ctx: (hist_eq_luma(img), {})


def _build_gamma(spec: dict, cache: dict, device: str) -> Method:
    from src.lowlight.baselines import gamma_correct
    g = spec.get("gamma", 1 / 2.2)
    return lambda img, ctx: (gamma_correct(img, g), {"gamma": g})


def _build_auto_gain(spec: dict, cache: dict, device: str) -> Method:
    from src.lowlight.auto_exposure import auto_gain
    tgt = spec.get("target", 0.45)

    def _ag(img, ctx):
        out, g = auto_gain(img, tgt)
        return out, {"gain": g, "target": tgt}
    return _ag


def _build_retinex(spec: dict, cache: dict, device: str) -> Method:
    from src.lowlight.pipeline import lowlight_conventional, retinex_params_from_cfg
    rp = retinex_params_from_cfg(spec.get("retinex"))

    def _ret(img, ctx):
        out, info = lowlight_conventional(
            img, rp, spec.get("denoiser", "bm3d"), spec.get("sigma_mode", "adaptive"),
            spec.get("sigma_factor", 1.0), spec.get("fixed_sigma", 0.02),
            spec.get("order", "denoise_first"))
        return out, _scalar_info(info)
    return _ret


# ------------------------------------------------------------------ composite
def _build_cascade(spec: dict, cache: dict, device: str) -> Method:
    from src.composite.cascade import Gates, cascade
    enh = build_method(spec["enhance"], cache, device)
    deb_spec = spec["deblur"]
    deb = build_method(deb_spec, cache, device)
    gates = Gates(**spec.get("gates", {}))
    needs_psf = deb_spec.get("type") == "deconv" and deb_spec.get("psf", "estimate") != "true"

    def _casc(img, ctx):
        def deblur_fn(x, psf):
            c = dict(ctx)
            c["psf"] = psf
            return deb(x, c)
        return cascade(img, spec["order"], lambda x: enh(x, ctx), deblur_fn, gates,
                       deb_spec.get("psf_kwargs"), needs_psf)
    return _casc


BUILDERS: dict[str, Callable[[dict, dict, str], Method]] = {
    "none": _build_none, "unsharp": _build_unsharp, "deconv": _build_deconv, "nafnet": _build_nafnet,
    "histeq": _build_histeq, "gamma": _build_gamma, "auto_gain": _build_auto_gain,
    "retinex": _build_retinex, "zerodce": _build_zerodce, "cascade": _build_cascade,
}


# ------------------------------------------------------------------ tuning grids
def expand_tuning(spec: dict, grid: dict[str, list[Any]]) -> list[tuple[dict, dict]]:
    """All variants of `spec` over a parameter grid. Keys may be dotted
    ('retinex.target_median'). Returns [(variant_spec, {param: value})]."""
    import itertools

    keys = list(grid)
    out = []
    for values in itertools.product(*(grid[k] for k in keys)):
        v = copy.deepcopy(spec)
        for k, val in zip(keys, values):
            set_dotted(v, k, val)
        out.append((v, dict(zip(keys, values))))
    return out


def set_dotted(spec: dict, key: str, value: Any) -> None:
    """spec['a']['b'] = value for key 'a.b' (missing levels are created)."""
    d = spec
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value
