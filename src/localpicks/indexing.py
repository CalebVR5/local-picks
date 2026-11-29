"""Compute and store each track's embedding and audio features.

Embeddings are cached on disk by file hash. Results are committed per track, so
an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from localpicks.audio import SAMPLE_RATE, AudioDecodeError, decode_windows
from localpicks.features import AudioFeatures, extract_features, is_silent
from localpicks.scanner import ScanError
from localpicks.store import embedding_path

ProgressFn = Callable[[int, int], None]


class Embedder(Protocol):
    model_id: str

    def embed(self, windows: list[np.ndarray], sample_rate: int) -> np.ndarray: ...


@dataclass
class IndexReport:
    processed: int = 0
    skipped: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)


def average_embedding(window_vectors: np.ndarray) -> np.ndarray:
    """Average unit-normalized window vectors into one unit-length vector.

    Input is (windows, dims), or (windows, layers, dims) for a model that keeps
    every hidden layer; each layer is then averaged across windows separately.
    """
    norms = np.linalg.norm(window_vectors, axis=-1, keepdims=True)
    mean = (window_vectors / norms).mean(axis=0)
    return (mean / np.linalg.norm(mean, axis=-1, keepdims=True)).astype(np.float32)


def load_tracks_with_status(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT t.track_id, t.file_path, t.file_hash, t.title, t.soundtrack,"
        " t.duration_seconds, a.mfcc_vector IS NOT NULL AS has_features"
        " FROM tracks t LEFT JOIN audio_features a USING (track_id)"
        " ORDER BY t.track_id"
    ).fetchall()


def index_tracks(
    conn: sqlite3.Connection,
    library: Path,
    tracks: list[sqlite3.Row],
    embedder: Embedder,
    cache_dir: Path,
    progress: ProgressFn | None = None,
) -> IndexReport:
    """Compute whatever is missing for each track."""
    if not library.is_dir():
        raise ScanError(f"Library folder not found (is the drive mounted?): {library}")

    report = IndexReport()
    for done, track in enumerate(tracks, start=1):
        cached = embedding_path(cache_dir, embedder.model_id, track["file_hash"])
        if track["has_features"] and cached.exists():
            report.skipped += 1
        else:
            _index_one(conn, library, track, embedder, cached, report)
        if progress:
            progress(done, len(tracks))
    return report


def _index_one(conn, library, track, embedder, cached, report) -> None:
    relative = track["file_path"]
    try:
        windows = decode_windows(library / relative, track["duration_seconds"])
    except AudioDecodeError as exc:
        if not library.is_dir():
            raise ScanError(f"Library disappeared during indexing: {library}") from exc
        report.failures.append((relative, str(exc)))
        return

    audible = [window for window in windows if not is_silent(window)]
    if not audible:
        report.failures.append((relative, "all windows silent"))
        return

    if not cached.exists():
        vectors = embedder.embed(audible, SAMPLE_RATE)
        _save_embedding(cached, average_embedding(vectors))
    if not track["has_features"]:
        _store_features(conn, track["track_id"], extract_features(audible, SAMPLE_RATE))
    report.processed += 1


def _save_embedding(path: Path, vector: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as handle:
        np.save(handle, vector)
    os.replace(partial, path)


def _store_features(conn, track_id: int, features: AudioFeatures) -> None:
    with conn:
        conn.execute(
            "INSERT INTO audio_features (track_id, mfcc_vector, bpm, musical_key, mode,"
            " loudness, spectral_centroid, onset_density, harmonic_percussive_ratio)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(track_id) DO UPDATE SET mfcc_vector = excluded.mfcc_vector,"
            " bpm = excluded.bpm, musical_key = excluded.musical_key,"
            " mode = excluded.mode, loudness = excluded.loudness,"
            " spectral_centroid = excluded.spectral_centroid,"
            " onset_density = excluded.onset_density,"
            " harmonic_percussive_ratio = excluded.harmonic_percussive_ratio",
            (
                track_id,
                features.mfcc_vector.tobytes(),
                features.bpm,
                features.musical_key,
                features.mode,
                features.loudness,
                features.spectral_centroid,
                features.onset_density,
                features.harmonic_percussive_ratio,
            ),
        )
