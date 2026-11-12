"""CLAP audio embeddings."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoProcessor, ClapModel

from localpicks.store import CLAP_MODEL_ID

# Unrelated prompts should embed far apart. In the defective
# laion/larger_clap_music checkpoint they all sat at 0.999 cosine.
_SANITY_PROMPTS = ["calm solo piano", "heavy metal electric guitar", "a dog barking"]
MAX_PROMPT_SIMILARITY = 0.9


class ModelSanityError(Exception):
    """The checkpoint loaded but does not behave like a trained CLAP model."""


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
        self._check_sanity()

    def embed_text(self, prompts: list[str]) -> np.ndarray:
        inputs = self._processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.get_text_features(**inputs)
        vectors = output.pooler_output.cpu().numpy()
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _check_sanity(self) -> None:
        vectors = self.embed_text(_SANITY_PROMPTS)
        similarity = vectors @ vectors.T
        worst = float(similarity[~np.eye(len(vectors), dtype=bool)].max())
        if worst > MAX_PROMPT_SIMILARITY:
            raise ModelSanityError(
                f"{self.model_id}: unrelated text prompts have cosine {worst:.3f}; "
                "the checkpoint looks untrained or broken."
            )

    def embed(self, windows: list[np.ndarray], sample_rate: int) -> np.ndarray:
        inputs = self._processor(
            audio=windows, sampling_rate=sample_rate, return_tensors="pt", padding=True
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.get_audio_features(**inputs)
        return output.pooler_output.cpu().numpy()
