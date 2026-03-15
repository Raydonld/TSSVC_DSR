from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Resolve repository root from installed/editable source layout."""
    return Path(__file__).resolve().parents[3]


def checkpoints_root() -> Path:
    """Resolve checkpoint root with env override and compatibility fallback."""
    env_candidates = [
        os.environ.get("VC_INFER_CKPT_ROOT"),
        os.environ.get("OSR_CKPT_ROOT"),
    ]
    for item in env_candidates:
        if item:
            return Path(item).resolve()

    root = project_root()
    preferred = root / "checkpoints"
    legacy = root / "ckpts"
    if preferred.exists() or not legacy.exists():
        return preferred
    return legacy


def configs_root() -> Path:
    return project_root() / "configs"
