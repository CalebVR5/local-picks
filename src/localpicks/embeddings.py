"""CLAP and MERT audio embeddings."""

from __future__ import annotations

import librosa
import numpy as np
import torch
from transformers import (
    AutoProcessor,
    ClapModel,
    HubertConfig,
    HubertModel,
    Wav2Vec2FeatureExtractor,
)

from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID

# Unrelated prompts should embed far apart. In the defective
# laion/larger_clap_music checkpoint they all sat at 0.999 cosine.
_SANITY_PROMPTS = ["calm solo piano", "heavy metal electric guitar", "a dog barking"]
MAX_PROMPT_SIMILARITY = 0.9


class ModelSanityError(Exception):
    """The checkpoint loaded but does not behave like a trained model."""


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


class MertEmbedder:
    """Turns windows of audio into per-layer MERT vectors.

    MERT-v1 is HuBERT with optional extras (a CQT branch, DeepNorm, attention
    relaxation) that this checkpoint's config switches off, so it loads into
    the HuBERT class that ships with transformers. That avoids running the
    repository's own code. Loading fails if any weight is missing or unused.
    """

    model_id = MERT_MODEL_ID

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        config = HubertConfig.from_pretrained(self.model_id)
        model, info = HubertModel.from_pretrained(
            self.model_id, config=config, output_loading_info=True
        )
        problems = {name: keys for name, keys in info.items() if keys}
        if problems:
            raise ModelSanityError(f"{self.model_id} did not load cleanly: {problems}")
        self._model = model.to(self.device).eval()
        self._extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id)
        self.sample_rate = self._extractor.sampling_rate
        self._check_sanity()

    def embed(self, windows: list[np.ndarray], sample_rate: int) -> np.ndarray:
        """Return (windows, layers, 768): each hidden layer averaged over time."""
        resampled = [
            librosa.resample(
                window, orig_sr=sample_rate, target_sr=self.sample_rate, res_type="soxr_hq"
            )
            for window in windows
        ]
        # Padding would need an attention mask through every layer; windows of
        # one track are almost always the same length, so batch only then.
        if len({len(window) for window in resampled}) == 1:
            return self._forward(resampled)
        return np.concatenate([self._forward([window]) for window in resampled])

    def _forward(self, windows: list[np.ndarray]) -> np.ndarray:
        inputs = self._extractor(
            windows, sampling_rate=self.sample_rate, return_tensors="pt"
        )
        with torch.inference_mode():
            output = self._model(
                inputs["input_values"].to(self.device), output_hidden_states=True
            )
        layers = torch.stack(output.hidden_states, dim=1)  # windows, layers, time, dim
        return layers.mean(dim=2).cpu().numpy()

    def _check_sanity(self) -> None:
        """A tone and noise must not embed as near-duplicates."""
        seconds = np.arange(self.sample_rate * 5) / self.sample_rate
        tone = (0.3 * np.sin(2 * np.pi * 440 * seconds)).astype(np.float32)
        noise = np.random.default_rng(0).standard_normal(len(seconds)).astype(np.float32) * 0.1
        vectors = self._forward([tone, noise]).mean(axis=1)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        similarity = float(vectors[0] @ vectors[1])
        if similarity > MAX_PROMPT_SIMILARITY:
            raise ModelSanityError(
                f"{self.model_id}: a tone and white noise have cosine {similarity:.3f}; "
                "the checkpoint looks untrained or broken."
            )
