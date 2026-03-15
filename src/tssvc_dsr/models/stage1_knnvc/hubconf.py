dependencies = ['torch', 'torchaudio', 'numpy']

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import logging
import json
from pathlib import Path
from typing import Optional


from .wavlm.WavLM import WavLM, WavLMConfig
from .hifigan.models import Generator as HiFiGAN
from .hifigan.utils import AttrDict
from .matcher import KNeighborsVC


def _load_checkpoint(local_path: Path, remote_url: str, device, progress: bool):
    """Load checkpoint from local path first, then fallback to URL."""
    if local_path.is_file():
        return torch.load(local_path, map_location=device)
    return torch.hub.load_state_dict_from_url(
        remote_url,
        map_location=device,
        progress=progress,
    )


def knn_vc(
    pretrained=True,
    progress=True,
    prematched=True,
    device='cuda',
    hifigan_checkpoint: Optional[str] = None,
    wavlm_checkpoint: Optional[str] = None,
) -> KNeighborsVC:
    """ Load kNN-VC (WavLM encoder and HiFiGAN decoder). Optionally use vocoder trained on `prematched` data. """
    hifigan, hifigan_cfg = hifigan_wavlm(
        pretrained,
        progress,
        prematched,
        device,
        checkpoint_path=hifigan_checkpoint,
    )
    wavlm = wavlm_large(pretrained, progress, device, checkpoint_path=wavlm_checkpoint)
    knnvc = KNeighborsVC(wavlm, hifigan, hifigan_cfg, device)
    return knnvc


def hifigan_wavlm(
    pretrained=True,
    progress=True,
    prematched=True,
    device='cuda',
    checkpoint_path: Optional[str] = None,
) -> HiFiGAN:
    """ Load pretrained hifigan trained to vocode wavlm features. Optionally use weights trained on `prematched` data. """
    cp = Path(__file__).parent.absolute()

    with open(cp/'hifigan'/'config_v1_wavlm.json') as f:
        data = f.read()
    json_config = json.loads(data)
    h = AttrDict(json_config)
    device = torch.device(device)

    generator = HiFiGAN(h).to(device)
    
    if pretrained:
        if checkpoint_path:
            state_dict_g = torch.load(checkpoint_path, map_location=device)
        else:
            local_path = cp / 'hifigan' / 'g_02500000.pt'
            url = "https://github.com/bshall/knn-vc/releases/download/v0.1/g_02500000.pt"
            state_dict_g = _load_checkpoint(local_path, url, device=device, progress=progress)
        generator.load_state_dict(state_dict_g['generator'])
    generator.eval()
    generator.remove_weight_norm()
    print(f"[HiFiGAN] Generator loaded with {sum([p.numel() for p in generator.parameters()]):,d} parameters.")
    return generator, h


def wavlm_large(pretrained=True, progress=True, device='cuda', checkpoint_path: Optional[str] = None) -> WavLM:
    """Load the WavLM large checkpoint from the original paper. See https://github.com/microsoft/unilm/tree/master/wavlm for details. """
    if torch.cuda.is_available() == False:
        if str(device) != 'cpu':
            logging.warning(f"Overriding device {device} to cpu since no GPU is available.")
            device = 'cpu'
    cp = Path(__file__).parent.absolute()
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    else:
        checkpoint = _load_checkpoint(
            cp / "wavlm" / "WavLM-Large.pt",
            "https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt",
            device=device,
            progress=progress,
        )
    
    cfg = WavLMConfig(checkpoint['cfg'])
    device = torch.device(device)
    model = WavLM(cfg)
    if pretrained:
        model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    print(f"WavLM-Large loaded with {sum([p.numel() for p in model.parameters()]):,d} parameters.")
    return model
