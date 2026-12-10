"""YAML config loading with simple `include` support and a stable hash."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A top-level `include: [a.yaml, ...]` list is merged first
    (paths relative to the including file), then the file's own keys override it."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    includes = cfg.pop("include", []) or []
    merged: dict[str, Any] = {}
    for inc in includes:
        merged = _deep_merge(merged, load_config(path.parent / inc))
    merged = _deep_merge(merged, cfg)
    merged.setdefault("_config_path", str(path))
    return merged


def config_hash(cfg: dict[str, Any]) -> str:
    """Short, stable hash of a config (ignores private `_` keys)."""
    clean = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def resolve_path(p: str | Path, root: Path = REPO_ROOT) -> Path:
    """Resolve a config path relative to the repo root unless absolute."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else root / p
