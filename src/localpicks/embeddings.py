"""CLAP audio embeddings."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoProcessor, ClapModel

from localpicks.store import CLAP_MODEL_ID


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


class ClapEmbedder:
    """Turns windows of 48 kHz mono audio into unit-length vectors."""

    model_id = CLAP_MODEL_ID

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = ClapModel.from_pretrained(self.model_id).to(self.device).eval()

    def embed(self, windows: list[np.ndarray], sample_rate: int) -> np.ndarray:
        inputs = self._processor(
            audio=windows, sampling_rate=sample_rate, return_tensors="pt", padding=True
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.get_audio_features(**inputs)
        return output.pooler_output.cpu().numpy()
