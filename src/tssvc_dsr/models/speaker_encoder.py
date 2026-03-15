from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class LSTMWithProjection(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, proj_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, proj_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.lstm.flatten_parameters()
        output, _ = self.lstm(x)
        return self.linear(output)


class LSTMWithoutProjection(nn.Module):
    def __init__(self, input_dim: int, lstm_dim: int, proj_dim: int, num_lstm_layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
        )
        self.linear = nn.Linear(lstm_dim, proj_dim, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.relu(self.linear(hidden[-1]))


class LSTMSpeakerEncoder(nn.Module):
    """Lightweight inference runtime for the upstream speaker encoder."""

    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 256,
        lstm_dim: int = 768,
        num_lstm_layers: int = 3,
        use_lstm_with_projection: bool = True,
    ) -> None:
        super().__init__()
        self.use_lstm_with_projection = use_lstm_with_projection
        if use_lstm_with_projection:
            layers: list[nn.Module] = [LSTMWithProjection(input_dim, lstm_dim, proj_dim)]
            for _ in range(num_lstm_layers - 1):
                layers.append(LSTMWithProjection(proj_dim, lstm_dim, proj_dim))
            self.layers = nn.Sequential(*layers)
        else:
            self.layers = LSTMWithoutProjection(input_dim, lstm_dim, proj_dim, num_lstm_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.layers(x)
        if self.use_lstm_with_projection:
            d = torch.nn.functional.normalize(d[:, -1], p=2, dim=1)
        else:
            d = torch.nn.functional.normalize(d, p=2, dim=1)
        return d

    @torch.no_grad()
    def compute_embedding(
        self,
        x: torch.Tensor,
        num_frames: int = 250,
        num_eval: int = 10,
        return_mean: bool = True,
    ) -> torch.Tensor:
        """Generate speaker embedding from 1xTxD features."""
        max_len = int(x.shape[1])
        if max_len < num_frames:
            num_frames = max_len
        offsets = np.linspace(0, max_len - num_frames, num=max(1, num_eval))

        frames_batch = []
        for offset in offsets:
            start = int(offset)
            end = int(offset + num_frames)
            frames_batch.append(x[:, start:end])

        embeds = self.forward(torch.cat(frames_batch, dim=0))
        if return_mean:
            embeds = torch.mean(embeds, dim=0, keepdim=True)
        return embeds


def _unwrap_state_dict(state: object) -> dict[str, torch.Tensor]:
    if isinstance(state, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            value = state.get(key)
            if isinstance(value, dict):
                state = value
                break
    if not isinstance(state, dict):
        raise TypeError("unsupported speaker checkpoint format")

    state_dict = dict(state)
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    return state_dict


def _load_checkpoint(path: Path) -> object:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_speaker_encoder(
    checkpoint_path: Path,
    device: torch.device,
    *,
    input_dim: int,
    proj_dim: int,
    lstm_dim: int,
    num_lstm_layers: int,
    use_lstm_with_projection: bool,
) -> LSTMSpeakerEncoder:
    model = LSTMSpeakerEncoder(
        input_dim=input_dim,
        proj_dim=proj_dim,
        lstm_dim=lstm_dim,
        num_lstm_layers=num_lstm_layers,
        use_lstm_with_projection=use_lstm_with_projection,
    )
    state = _load_checkpoint(checkpoint_path)
    state_dict = _unwrap_state_dict(state)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model
