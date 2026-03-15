from __future__ import annotations

import re
from pathlib import Path

from .paths import checkpoints_root


def resolve_stage1_checkpoints() -> tuple[Path, Path, list[Path], list[Path]]:
    ckpt_root = checkpoints_root() / "stage1_knnvc"

    hifigan_candidates = [
        ckpt_root / "hifigan" / "g_00125000.pt",
    ]
    wavlm_candidates = [
        ckpt_root / "wavlm" / "WavLM-Large.pt",
    ]
    hifigan_model = next((p for p in hifigan_candidates if p.is_file()), hifigan_candidates[0])
    wavlm_model = next((p for p in wavlm_candidates if p.is_file()), wavlm_candidates[0])
    return hifigan_model, wavlm_model, hifigan_candidates, wavlm_candidates


def validate_checkpoint_exists(path: Path, candidates: list[Path], label: str) -> None:
    if path.is_file():
        return
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"{label} checkpoint not found. tried: {tried}")


def resolve_stage2_model_default(cross: bool) -> Path:
    name = "sovits5.0_all" if cross else "sovits5.0_all_nocross"
    return checkpoints_root() / "stage2_sovits" / "chkpt" / name


def resolve_stage2_speaker_encoder_checkpoint() -> Path:
    return checkpoints_root() / "stage2_sovits" / "speaker_pretrain" / "best_model.pth.tar"


def resolve_checkpoint_file(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"model path not found: {path}")

    candidates = sorted([p for p in path.iterdir() if p.is_file() and p.suffix in {".pt", ".pth"}])
    if not candidates:
        raise FileNotFoundError(f"no .pt/.pth checkpoint found in: {path}")

    def _score(p: Path) -> tuple[int, float]:
        m = re.search(r"_(\d+)\.(pt|pth)$", p.name)
        step = int(m.group(1)) if m else -1
        return step, p.stat().st_mtime

    return sorted(candidates, key=_score)[-1]
