"""Where cached embeddings live on disk. Imports no ML libraries."""

from __future__ import annotations

from pathlib import Path

CLAP_MODEL_ID = "laion/larger_clap_general"


class SearchError(Exception):
    """The index is missing or a search request cannot be answered."""


def embedding_path(cache_dir: Path, model_id: str, file_hash: str) -> Path:
    return cache_dir / "embeddings" / model_id.replace("/", "--") / f"{file_hash}.npy"
