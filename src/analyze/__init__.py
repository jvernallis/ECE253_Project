"""Artifact analysis (proposal Fig. 6): blur (L, theta), mean luma, noise sigma."""
from .blur_psf import PSFEstimate, angle_error, estimate_psf
from .luma import luma_stats
from .noise import estimate_noise_sigma


def analyze_image(img, psf_kwargs: dict | None = None, estimate_blur: bool = True) -> dict:
    """All artifact-analysis scores for one image (used for stage gating)."""
    out = dict(luma_stats(img))
    out["noise_sigma"] = estimate_noise_sigma(img)
    if estimate_blur:
        e = estimate_psf(img, **(psf_kwargs or {}))
        out.update(blur_length=e.length, blur_theta=e.theta, blur_score=e.length_score)
    return out


__all__ = ["PSFEstimate", "angle_error", "estimate_psf", "luma_stats", "estimate_noise_sigma",
           "analyze_image"]
