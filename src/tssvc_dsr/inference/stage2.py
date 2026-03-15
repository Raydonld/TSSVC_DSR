from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from tssvc_dsr.models.stage2_sovits.feature_retrieval import DummyRetrieval
from tssvc_dsr.models.stage2_sovits.hubert.inference import load_model as load_hubert_model
from tssvc_dsr.models.stage2_sovits.hubert.inference import pred_vec_array, resolve_model_path as resolve_hubert_model_path
from tssvc_dsr.models.stage2_sovits.pitch.inference import compute_f0_sing
from tssvc_dsr.models.stage2_sovits.svc_runtime import load_svc_model, run_svc_forward
from tssvc_dsr.models.stage2_sovits.vits.models import SynthesizerInfer
from tssvc_dsr.models.stage2_sovits.whisper.inference import load_model as load_whisper_model
from tssvc_dsr.models.stage2_sovits.whisper.inference import pred_ppg_array, resolve_model_path as resolve_whisper_model_path
from tssvc_dsr.utils.audio import collect_audio_files
from tssvc_dsr.utils.checkpoints import resolve_checkpoint_file, resolve_stage2_model_default
from tssvc_dsr.utils.paths import checkpoints_root, configs_root


def _resolve_infer_spk(src_path: Path, input_root: Path, spk_file: Path | None, spk_root: Path | None) -> Path:
    if spk_file is not None:
        return spk_file

    assert spk_root is not None
    rel = src_path.relative_to(input_root)
    if len(rel.parts) >= 2:
        speaker_name = rel.parts[0]
    elif rel.parent.name not in {"", "."}:
        speaker_name = rel.parent.name
    else:
        speaker_name = rel.stem

    spk_path = spk_root / f"{speaker_name}.spk.npy"
    if not spk_path.is_file():
        raise FileNotFoundError(
            f"speaker embedding not found: {spk_path}. "
            "Use --spk-file for one shared speaker embedding or prepare <spk-root>/<speaker>.spk.npy"
        )
    return spk_path


def _apply_pitch_shift(pit: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return pit.astype(np.float32, copy=False)

    pit = pit.astype(np.float32, copy=False)
    source = pit[pit > 0]
    if source.size == 0:
        return pit

    ratio = 2 ** (shift / 12)
    return pit * ratio


def run_stage2_batch(
    input_root: Path,
    output_root: Path,
    spk_file: Path | None = None,
    spk_root: Path | None = None,
    shift: int = 0,
    cross: bool = False,
    config: Path | None = None,
    model: Path | None = None,
) -> int:
    import librosa
    import torch
    from omegaconf import OmegaConf
    from scipy.io.wavfile import write

    if not input_root.is_dir():
        raise FileNotFoundError(f"input root not found: {input_root}")

    if (spk_file is None) == (spk_root is None):
        raise ValueError("set exactly one of --spk-file or --spk-root")

    ckpt_root = checkpoints_root()
    os.environ.setdefault("OSR_CKPT_ROOT", str(ckpt_root.resolve()))

    if config is not None:
        resolved_config = config.resolve()
    else:
        resolved_config = (configs_root() / "stage2" / ("base.yaml" if cross else "base_nocross.yaml")).resolve()

    if model is not None:
        model_input = model.resolve()
    else:
        model_input = resolve_stage2_model_default(cross).resolve()
    resolved_model = resolve_checkpoint_file(model_input)

    if not resolved_config.is_file():
        raise FileNotFoundError(f"config not found: {resolved_config}")
    if not resolved_model.is_file():
        raise FileNotFoundError(f"model not found: {resolved_model}")

    resolved_spk_file = spk_file.resolve() if spk_file else None
    resolved_spk_root = spk_root.resolve() if spk_root else None
    if resolved_spk_file is not None and not resolved_spk_file.is_file():
        raise FileNotFoundError(f"spk file not found: {resolved_spk_file}")
    if resolved_spk_root is not None and not resolved_spk_root.is_dir():
        raise FileNotFoundError(f"spk root not found: {resolved_spk_root}")

    source_files = collect_audio_files(input_root)
    if not source_files:
        raise RuntimeError(f"no input audio found under: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = str(device)

    hp = OmegaConf.load(str(resolved_config))
    svc_model = SynthesizerInfer(
        hp.data.filter_length // 2 + 1,
        hp.data.segment_size // hp.data.hop_length,
        hp,
    )
    load_svc_model(str(resolved_model), svc_model)
    svc_model.eval()
    svc_model.to(device)

    whisper = load_whisper_model(resolve_whisper_model_path("whisper_pretrain/large-v2.pt"), device_str)
    hubert = load_hubert_model(resolve_hubert_model_path("hubert_pretrain/hubert-soft-0d54a1f4.pt"), device_str)
    retrieval = DummyRetrieval()

    spk_cache: dict[Path, torch.Tensor] = {}

    for src_path in tqdm(source_files, desc="stage2 so-vits"):
        rel = src_path.relative_to(input_root)
        out_dir = (output_root / rel.parent).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        infer_spk = _resolve_infer_spk(src_path, input_root, resolved_spk_file, resolved_spk_root)
        if infer_spk not in spk_cache:
            spk_cache[infer_spk] = torch.FloatTensor(np.load(str(infer_spk)))
        spk = spk_cache[infer_spk]

        ppg = pred_ppg_array(whisper, str(src_path.resolve()), device_str)
        ppg = torch.FloatTensor(np.repeat(ppg, 2, axis=0))

        vec = pred_vec_array(hubert, str(src_path.resolve()), device_str)
        vec = torch.FloatTensor(np.repeat(vec, 2, axis=0))

        pit_np = compute_f0_sing(str(src_path.resolve()), device_str)
        pit_np = _apply_pitch_shift(np.asarray(pit_np), shift)
        pit = torch.FloatTensor(pit_np)

        out_audio = run_svc_forward(svc_model, retrieval, spk, pit, ppg, vec, hp, device)
        out_audio = librosa.resample(out_audio, orig_sr=hp.data.sampling_rate, target_sr=16000)

        out_path = out_dir / src_path.name
        write(str(out_path), 16000, out_audio)

    print(f"[stage2] done: {len(source_files)} files -> {output_root}")
    return len(source_files)
