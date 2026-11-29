"""Where cached embeddings live on disk. Imports no ML libraries."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLAP_MODEL_ID = "laion/larger_clap_general"
MERT_MODEL_ID = "m-a-p/MERT-v1-95M"


class SearchError(Exception):
    """The index is missing or a search request cannot be answered."""


def embedding_path(cache_dir: Path, model_id: str, file_hash: str) -> Path:
    return cache_dir / "embeddings" / model_id.replace("/", "--") / f"{file_hash}.npy"


def load_embedding(path: Path, layer: int | None = None) -> np.ndarray:
    """Load one track vector with unit length.

    CLAP files hold one vector. MERT files hold one vector per hidden layer
    (13 x 768). MERT's default reduction is the mean of all layers, fixed in
    advance, so no layer is picked by looking at evaluation results. Pass
    `layer` only for the per-layer diagnostic.
    """
    stored = np.load(path)
    if stored.ndim == 1:
        if layer is not None:
            raise ValueError(f"{path} has no layers to choose from")
        vector = stored
    elif layer is not None:
        vector = stored[layer]
    else:
        unit_layers = stored / np.linalg.norm(stored, axis=1, keepdims=True)
        vector = unit_layers.mean(axis=0)
    return (vector / np.linalg.norm(vector)).astype(np.float32)
