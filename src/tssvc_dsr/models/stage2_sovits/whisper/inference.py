import argparse
from pathlib import Path

import numpy as np
import torch

from tssvc_dsr.utils.paths import checkpoints_root

try:
    from .audio import load_audio, log_mel_spectrogram
    from .model import ModelDimensions, Whisper
except ImportError:
    from whisper.audio import load_audio, log_mel_spectrogram
    from whisper.model import ModelDimensions, Whisper


def _is_cpu_device(device) -> bool:
    return str(device) == "cpu"


def load_model(path, device) -> Whisper:
    if not Path(path).is_file():
        path = resolve_model_path(path)
    checkpoint = torch.load(path, map_location="cpu")
    dims = ModelDimensions(**checkpoint["dims"])
    model = Whisper(dims)
    del model.decoder
    cut = len(model.encoder.blocks) // 4
    cut = -1 * cut
    del model.encoder.blocks[cut:]
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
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


def pred_ppg_array(whisper: Whisper, wav_path: str, device) -> np.ndarray:
    audio = load_audio(wav_path)
    audln = audio.shape[0]
    ppg_a: list[np.ndarray] = []
    idx_s = 0

    while idx_s + 15 * 16000 < audln:
        short = audio[idx_s:idx_s + 15 * 16000]
        idx_s = idx_s + 15 * 16000
        ppgln = 15 * 16000 // 320
        mel = log_mel_spectrogram(short).to(device)
        if not _is_cpu_device(device):
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper.encoder(mel.unsqueeze(0)).squeeze().data.cpu().float().numpy()
            ppg = ppg[:ppgln,]
            ppg_a.append(ppg)

    if idx_s < audln:
        short = audio[idx_s:audln]
        ppgln = (audln - idx_s) // 320
        mel = log_mel_spectrogram(short).to(device)
        if not _is_cpu_device(device):
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper.encoder(mel.unsqueeze(0)).squeeze().data.cpu().float().numpy()
            ppg = ppg[:ppgln,]
            ppg_a.append(ppg)

    if not ppg_a:
        return np.zeros((0, 1024), dtype=np.float32)
    return np.concatenate(ppg_a, axis=0).astype(np.float32, copy=False)


def pred_ppg(whisper: Whisper, wav_path, ppg_path, device):
    ppg = pred_ppg_array(whisper, wav_path, device)
    np.save(ppg_path, ppg, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--wav", help="wav", dest="wav", required=True)
    parser.add_argument("-p", "--ppg", help="ppg", dest="ppg", required=True)
    args = parser.parse_args()
    print(args.wav)
    print(args.ppg)

    wav_path = args.wav
    ppg_path = args.ppg

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = resolve_model_path("whisper_pretrain/large-v2.pt")
    whisper = load_model(model_path, device)
    pred_ppg(whisper, wav_path, ppg_path, device)
