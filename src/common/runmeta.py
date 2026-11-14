"""Run metadata: package versions, git commit, third-party commits, config.

Every results CSV gets a sibling `<name>.meta.json` written by `write_run_metadata`.
"""
from __future__ import annotations

import datetime as _dt
import importlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .config import REPO_ROOT, config_hash

TRACKED_PACKAGES = [
    "numpy", "scipy", "skimage", "cv2", "torch", "torchvision", "pandas",
    "matplotlib", "yaml", "bm3d", "imagecorruptions", "PIL",
]


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            mod = importlib.import_module(name)
            out[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - optional packages
            out[name] = "not installed"
    if out.get("imagecorruptions") == "unknown":
        try:
            from importlib.metadata import version

            out["imagecorruptions"] = version("imagecorruptions")
        except Exception:  # noqa: BLE001
            pass
    return out


def git_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    def _run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    try:
        commit = _run("rev-parse", "HEAD")
        dirty = bool(_run("status", "--porcelain"))
        return {"commit": commit or "none", "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": "unavailable", "dirty": None}


def third_party_versions(repo: Path = REPO_ROOT) -> dict[str, Any]:
    f = repo / "third_party" / "versions.yaml"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_metadata(cfg: dict[str, Any] | None = None, extra: dict[str, Any] | None = None
                 ) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "packages": package_versions(),
        "git": git_info(),
        "third_party": third_party_versions(),
    }
    if cfg is not None:
        meta["config_hash"] = config_hash(cfg)
        meta["config"] = cfg
    if extra:
        meta.update(extra)
    return meta


def write_run_metadata(csv_path: str | Path, cfg: dict[str, Any] | None = None,
                       extra: dict[str, Any] | None = None) -> Path:
    csv_path = Path(csv_path)
    out = csv_path.with_suffix(".meta.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(run_metadata(cfg, extra), f, indent=2, default=str)
    return out
