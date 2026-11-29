"""FMA-small sanity check: do the embeddings carry genre?

The game library has no genre truth, so FMA-small (8,000 clips of 30 s, 8
balanced genres) gives a one-off check on real labels. Clips go through the
same pipeline as library tracks: three 10-second windows at 25/50/75%. Genre
accuracy is reported on FMA's official test split two ways: logistic
regression trained on the train split, and a 10-nearest-neighbour vote
against the train split. Chance is 12.5%.
"""

from __future__ import annotations

import csv
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from localpicks.audio import SAMPLE_RATE, AudioDecodeError, decode_windows
from localpicks.features import is_silent, mfcc_vector
from localpicks.indexing import average_embedding
from localpicks.store import load_embedding

CLIP_SECONDS = 30.0
NEIGHBOURS = 10
SEED = 565
MFCC = "mfcc"


@dataclass(frozen=True)
class Clip:
    track_id: int
    genre: str
    split: str  # training, validation or test
    path: Path


@dataclass(frozen=True)
class GenreScore:
    representation: str
    train: int
    test: int
    logistic_accuracy: float
    knn_accuracy: float


def read_clips(fma_dir: Path) -> list[Clip]:
    """Small-subset clips from fma_metadata/tracks.csv (two header rows)."""
    path = fma_dir / "fma_metadata" / "tracks.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        top, sub = next(reader), next(reader)
        next(reader)  # the "track_id" row
        column = {(a, b): i for i, (a, b) in enumerate(zip(top, sub))}
        subset = column[("set", "subset")]
        split = column[("set", "split")]
        genre = column[("track", "genre_top")]
        clips = []
        for row in reader:
            if row[subset] != "small":
                continue
            track_id = int(row[0])
            name = f"{track_id:06d}"
            clips.append(
                Clip(track_id, row[genre], row[split],
                     fma_dir / "fma_small" / name[:3] / f"{name}.mp3")
            )  # fmt: skip
    return clips


def cache_path(fma_dir: Path, model: str, track_id: int) -> Path:
    return fma_dir / "embeddings" / model.replace("/", "--") / f"{track_id:06d}.npy"


def embed_clips(
    fma_dir: Path,
    clips: list[Clip],
    embedders: list,
    progress: Callable[[int, int], None] | None = None,
) -> list[tuple[int, str]]:
    """Cache every missing vector; returns (track_id, reason) for failures."""
    failures = []
    models = [e.model_id for e in embedders] + [MFCC]
    for done, clip in enumerate(clips, start=1):
        wanted = [m for m in models if not cache_path(fma_dir, m, clip.track_id).exists()]
        if wanted:
            try:
                windows = [w for w in decode_windows(clip.path, CLIP_SECONDS) if not is_silent(w)]
                if not windows:
                    raise AudioDecodeError("all windows silent")
            except AudioDecodeError as exc:
                failures.append((clip.track_id, str(exc)))
                windows = None
            if windows:
                for embedder in embedders:
                    if embedder.model_id in wanted:
                        vectors = embedder.embed(windows, SAMPLE_RATE)
                        _save(cache_path(fma_dir, embedder.model_id, clip.track_id),
                              average_embedding(vectors))  # fmt: skip
                if MFCC in wanted:
                    _save(cache_path(fma_dir, MFCC, clip.track_id), mfcc_vector(windows, SAMPLE_RATE))
        if progress:
            progress(done, len(clips))
    return failures


def load_vectors(fma_dir: Path, clips: list[Clip], model: str) -> tuple[list[Clip], np.ndarray]:
    """Vectors for clips that have them, unit length; MFCC is standardized first."""
    found = [c for c in clips if cache_path(fma_dir, model, c.track_id).exists()]
    if model == MFCC:
        matrix = np.stack([np.load(cache_path(fma_dir, model, c.track_id)) for c in found])
        spread = matrix.std(axis=0)
        spread[spread == 0] = 1.0
        matrix = (matrix - matrix.mean(axis=0)) / spread
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return found, matrix.astype(np.float32)
    return found, np.stack([load_embedding(cache_path(fma_dir, model, c.track_id)) for c in found])


def genre_accuracy(name: str, clips: list[Clip], vectors: np.ndarray) -> GenreScore:
    from sklearn.linear_model import LogisticRegression

    genres = np.array([c.genre for c in clips])
    train = np.array([c.split == "training" for c in clips])
    test = np.array([c.split == "test" for c in clips])

    model = LogisticRegression(max_iter=2000, random_state=SEED)
    model.fit(vectors[train], genres[train])
    logistic = float(np.mean(model.predict(vectors[test]) == genres[test]))

    return GenreScore(
        name, int(train.sum()), int(test.sum()), logistic,
        knn_accuracy(vectors[train], genres[train], vectors[test], genres[test]),
    )  # fmt: skip


def knn_accuracy(
    train: np.ndarray, train_labels: np.ndarray, test: np.ndarray, test_labels: np.ndarray
) -> float:
    """Majority vote of the NEIGHBOURS most cosine-similar training clips;
    ties go to the label of the nearest of the tied genres."""
    similarity = test @ train.T
    correct = 0
    for row, truth in zip(similarity, test_labels):
        nearest = np.argsort(-row)[:NEIGHBOURS]
        votes = Counter(train_labels[nearest].tolist())
        best = max(votes.values())
        tied = {g for g, n in votes.items() if n == best}
        winner = next(train_labels[i] for i in nearest if train_labels[i] in tied)
        correct += winner == truth
    return correct / len(test_labels)


def write_scores(rows: list[GenreScore], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["representation", "train_clips", "test_clips",
                         "logistic_accuracy", "knn10_accuracy", "chance"])  # fmt: skip
        for row in rows:
            writer.writerow([row.representation, row.train, row.test,
                             f"{row.logistic_accuracy:.4f}", f"{row.knn_accuracy:.4f}", "0.125"])  # fmt: skip


def _save(path: Path, vector: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as handle:
        np.save(handle, vector)
    os.replace(partial, path)
