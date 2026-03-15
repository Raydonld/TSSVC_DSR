import argparse
from pathlib import Path

import librosa
import numpy as np
import torch

from tssvc_dsr.utils.paths import checkpoints_root

try:
    from . import hubert_model
except ImportError:
    from hubert import hubert_model


def _is_cpu_device(device) -> bool:
    return str(device) == "cpu"


def load_audio(file: str, sr: int = 16000):
    x, _ = librosa.load(file, sr=sr)
    return x


def load_model(path, device):
    if not Path(path).is_file():
        path = resolve_model_path(path)
    model = hubert_model.hubert_soft(path)
    model.eval()
    if not _is_cpu_device(device):
        model.half()
    model.to(device)
    return model


def resolve_model_path(relative_path: str) -> str:
    candidates: list[Path] = [
        checkpoints_root() / "stage2_sovits" / relative_path,
    ]

    for path in candidates:
        if path.is_file():
            return str(path)
    return str(candidates[0])


def pred_vec_array(model, wav_path: str, device) -> np.ndarray:
    audio = load_audio(wav_path)
    audln = audio.shape[0]
    vec_a: list[np.ndarray] = []
    idx_s = 0

    while idx_s + 20 * 16000 < audln:
        feats = audio[idx_s:idx_s + 20 * 16000]
        feats = torch.from_numpy(feats).to(device)
        feats = feats[None, None, :]
        if not _is_cpu_device(device):
            feats = feats.half()
        with torch.no_grad():
            vec = model.units(feats).squeeze().data.cpu().float().numpy()
            vec_a.append(vec)
        idx_s = idx_s + 20 * 16000

    if idx_s < audln:
        feats = audio[idx_s:audln]
        feats = torch.from_numpy(feats).to(device)
        feats = feats[None, None, :]
        if not _is_cpu_device(device):
            feats = feats.half()
        with torch.no_grad():
            vec = model.units(feats).squeeze().data.cpu().float().numpy()
            vec_a.append(vec)

    if not vec_a:
        return np.zeros((0, 256), dtype=np.float32)
    return np.concatenate(vec_a, axis=0).astype(np.float32, copy=False)


def pred_vec(model, wav_path, vec_path, device):
    vec = pred_vec_array(model, wav_path, device)
    np.save(vec_path, vec, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--wav", help="wav", dest="wav", required=True)
    parser.add_argument("-v", "--vec", help="vec", dest="vec", required=True)
    args = parser.parse_args()
    print(args.wav)
    print(args.vec)

    wav_path = args.wav
    vec_path = args.vec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_model_path("hubert_pretrain/hubert-soft-0d54a1f4.pt")
    hubert = load_model(model_path, device)
    pred_vec(hubert, wav_path, vec_path, device)
