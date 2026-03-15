from __future__ import annotations

import json
import re
from pathlib import Path

import librosa
import numpy as np
import scipy.signal
import torch

from tssvc_dsr.models.speaker_encoder import load_speaker_encoder
from tssvc_dsr.utils.audio import AUDIO_EXTENSIONS, collect_audio_files
from tssvc_dsr.utils.checkpoints import resolve_stage2_speaker_encoder_checkpoint
from tssvc_dsr.utils.paths import configs_root

_DEFAULT_CONFIG = {
    "audio": {
        "num_mels": 80,
        "fft_size": 1024,
        "sample_rate": 16000,
        "win_length": 1024,
        "hop_length": 256,
        "preemphasis": 0.98,
        "min_level_db": -100.0,
        "ref_level_db": 20.0,
        "signal_norm": True,
        "symmetric_norm": True,
        "max_norm": 4.0,
        "clip_norm": True,
        "mel_fmin": 0.0,
        "mel_fmax": 8000.0,
        "do_trim_silence": True,
        "trim_db": 60,
        "do_sound_norm": True,
    },
    "model": {
        "input_dim": 80,
        "proj_dim": 256,
        "lstm_dim": 768,
        "num_lstm_layers": 3,
        "use_lstm_with_projection": True,
    },
}


def _read_json_with_comments(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\\\n", "", text)
    text = re.sub(r"//.*\n", "\n", text)
    return json.loads(text)


def _load_config(config: Path | None) -> dict:
    if config is None:
        default_path = configs_root() / "stage2" / "speaker_encoder.json"
        if not default_path.is_file():
            return _DEFAULT_CONFIG
        config = default_path

    if not config.is_file():
        raise FileNotFoundError(f"speaker encoder config not found: {config}")

    try:
        parsed = json.loads(config.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        parsed = _read_json_with_comments(config)

    cfg = {
        "audio": dict(_DEFAULT_CONFIG["audio"]),
        "model": dict(_DEFAULT_CONFIG["model"]),
    }

    audio = parsed.get("audio") if isinstance(parsed, dict) else None
    if isinstance(audio, dict):
        cfg["audio"].update(audio)

    model = None
    if isinstance(parsed, dict):
        if isinstance(parsed.get("model"), dict):
            model = parsed["model"]
        elif isinstance(parsed.get("model_params"), dict):
            model = parsed["model_params"]
    if isinstance(model, dict):
        cfg["model"].update(model)

    return cfg


def _collect_input_wavs(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        resolved = item.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"input path not found: {resolved}")

        if resolved.is_file():
            if resolved.suffix.lower() not in AUDIO_EXTENSIONS:
                raise ValueError(f"not an audio file: {resolved}")
            files.append(resolved)
            continue

        files.extend(collect_audio_files(resolved))

    unique = sorted(set(files))
    if not unique:
        raise RuntimeError("no input audio files found for speaker embedding")
    return unique


def _trim_silence(wav: np.ndarray, sample_rate: int, win_length: int, hop_length: int, trim_db: int) -> np.ndarray:
    margin = int(sample_rate * 0.01)
    if wav.shape[0] > margin * 2:
        wav = wav[margin:-margin]
    try:
        return librosa.effects.trim(wav, top_db=trim_db, frame_length=win_length, hop_length=hop_length)[0]
    except ValueError:
        return wav


def _sound_norm(wav: np.ndarray) -> np.ndarray:
    max_abs = float(np.max(np.abs(wav)))
    if max_abs < 1e-7:
        return wav
    return wav / max_abs * 0.95


def _normalize_spec(spec: np.ndarray, cfg: dict) -> np.ndarray:
    if not bool(cfg.get("signal_norm", True)):
        return spec

    spec = spec - float(cfg.get("ref_level_db", 20.0))
    min_level_db = float(cfg.get("min_level_db", -100.0))
    max_norm = float(cfg.get("max_norm", 4.0))
    symmetric_norm = bool(cfg.get("symmetric_norm", True))
    clip_norm = bool(cfg.get("clip_norm", True))

    spec_norm = (spec - min_level_db) / (-min_level_db)
    if symmetric_norm:
        spec_norm = (2 * max_norm) * spec_norm - max_norm
        if clip_norm:
            spec_norm = np.clip(spec_norm, -max_norm, max_norm)
        return spec_norm

    spec_norm = max_norm * spec_norm
    if clip_norm:
        spec_norm = np.clip(spec_norm, 0, max_norm)
    return spec_norm


def _wav_to_mel(wav: np.ndarray, audio_cfg: dict) -> np.ndarray:
    preemphasis = float(audio_cfg.get("preemphasis", 0.0))
    if preemphasis != 0.0:
        wav = scipy.signal.lfilter([1, -preemphasis], [1], wav)

    n_fft = int(audio_cfg.get("fft_size", 1024))
    hop_length = int(audio_cfg.get("hop_length", 256))
    win_length = int(audio_cfg.get("win_length", 1024))
    sr = int(audio_cfg.get("sample_rate", 16000))
    n_mels = int(audio_cfg.get("num_mels", 80))
    mel_fmin = float(audio_cfg.get("mel_fmin", 0.0))
    mel_fmax = float(audio_cfg.get("mel_fmax", sr // 2))

    stft = librosa.stft(
        y=wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=True,
        pad_mode="reflect",
    )
    magnitude = np.abs(stft)
    mel_basis = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=mel_fmin,
        fmax=mel_fmax,
    )
    mel = np.dot(mel_basis, magnitude)

    # Match upstream pipeline: db conversion with spec_gain=20, then range normalization.
    mel_db = 20.0 * np.log10(np.maximum(1e-5, mel))
    mel_db = _normalize_spec(mel_db, audio_cfg)
    return mel_db.astype(np.float32)


def run_build_spk(
    inputs: list[Path],
    output_file: Path,
    checkpoint: Path | None = None,
    config: Path | None = None,
    device: str = "cuda",
    num_frames: int = 250,
    num_eval: int = 10,
) -> int:
    wav_files = _collect_input_wavs(inputs)

    cfg = _load_config(config.resolve() if config else None)
    audio_cfg = cfg["audio"]
    model_cfg = cfg["model"]

    if checkpoint is None:
        resolved_checkpoint = resolve_stage2_speaker_encoder_checkpoint().resolve()
    else:
        resolved_checkpoint = checkpoint.resolve()
    if not resolved_checkpoint.is_file():
        raise FileNotFoundError(f"speaker encoder checkpoint not found: {resolved_checkpoint}")

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[build-spk] cuda requested but unavailable, fallback to cpu")
        runtime_device = torch.device("cpu")
    else:
        runtime_device = torch.device(device)

    speaker_encoder = load_speaker_encoder(
        resolved_checkpoint,
        runtime_device,
        input_dim=int(model_cfg.get("input_dim", 80)),
        proj_dim=int(model_cfg.get("proj_dim", 256)),
        lstm_dim=int(model_cfg.get("lstm_dim", 768)),
        num_lstm_layers=int(model_cfg.get("num_lstm_layers", 3)),
        use_lstm_with_projection=bool(model_cfg.get("use_lstm_with_projection", True)),
    )

    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    win_length = int(audio_cfg.get("win_length", 1024))
    hop_length = int(audio_cfg.get("hop_length", 256))
    trim_db = int(audio_cfg.get("trim_db", 60))

    embeddings: list[np.ndarray] = []
    for wav_path in wav_files:
        wav, _ = librosa.load(str(wav_path), sr=sample_rate)
        if bool(audio_cfg.get("do_trim_silence", True)):
            wav = _trim_silence(wav, sample_rate, win_length, hop_length, trim_db)
        if bool(audio_cfg.get("do_sound_norm", True)):
            wav = _sound_norm(wav)
        if wav.size == 0:
            continue

        mel = _wav_to_mel(wav, audio_cfg)
        mel_tensor = torch.from_numpy(mel.T).unsqueeze(0).to(runtime_device)
        emb = speaker_encoder.compute_embedding(mel_tensor, num_frames=num_frames, num_eval=num_eval)
        embeddings.append(emb.squeeze(0).detach().cpu().numpy())

    if not embeddings:
        raise RuntimeError("failed to extract speaker embeddings from input wav files")

    merged = np.vstack(embeddings).mean(axis=0).astype(np.float32)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_file), merged, allow_pickle=False)

    saved_path = output_file if str(output_file).endswith(".npy") else Path(f"{output_file}.npy")
    print(f"[build-spk] done: {len(wav_files)} wav(s) -> {saved_path}")
    return len(wav_files)
