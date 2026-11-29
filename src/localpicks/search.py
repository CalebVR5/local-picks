"""Exact nearest-neighbour search over cached track embeddings."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from localpicks.store import SearchError, embedding_path, load_embedding

DEFAULT_RESULTS = 10


@dataclass(frozen=True)
class Neighbour:
    track_id: int
    title: str
    soundtrack: str | None
    source_label: str | None
    bpm: float | None
    similarity: float


def build_index(
    conn: sqlite3.Connection, cache_dir: Path, model_id: str, index_path: Path
) -> int:
    """Rebuild the index from cached embeddings and return its size."""
    rows = conn.execute(
        "SELECT t.track_id, t.file_hash FROM tracks t"
        " JOIN audio_features a USING (track_id)"
        " WHERE a.mfcc_vector IS NOT NULL ORDER BY t.track_id"
    ).fetchall()
    paths = [
        (row["track_id"], embedding_path(cache_dir, model_id, row["file_hash"]))
        for row in rows
    ]
    available = [(track_id, path) for track_id, path in paths if path.exists()]
    if not available:
        raise SearchError("No embeddings found. Run `localpicks features` first.")

    vectors = np.stack([load_embedding(path) for _, path in available])
    # The vectors have unit length, so inner product is cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    partial = index_path.with_suffix(".partial")
    faiss.write_index(index, str(partial))
    with conn:
        conn.execute("UPDATE audio_features SET clap_index_row = NULL")
        conn.executemany(
            "UPDATE audio_features SET clap_index_row = ? WHERE track_id = ?",
            [(row, track_id) for row, (track_id, _) in enumerate(available)],
        )
        os.replace(partial, index_path)
    return len(available)


def load_index(index_path: Path) -> faiss.Index:
    if not index_path.exists():
        raise SearchError("No search index. Run `localpicks build-index` first.")
    return faiss.read_index(str(index_path))


def find_seeds(conn: sqlite3.Connection, text: str) -> list[sqlite3.Row]:
    """Find indexed tracks by exact title, or by partial title if none match."""
    indexed = _indexed_tracks(conn)
    wanted = text.casefold().strip()
    exact = [row for row in indexed if row["title"].casefold() == wanted]
    if exact:
        return exact
    return [row for row in indexed if wanted in row["title"].casefold()]


def get_seed_by_id(conn: sqlite3.Connection, track_id: int) -> sqlite3.Row:
    for row in _indexed_tracks(conn):
        if row["track_id"] == track_id:
            return row
    raise SearchError(f"Track {track_id} is not in the search index.")


def nearest_tracks(
    conn: sqlite3.Connection,
    index: faiss.Index,
    seed: sqlite3.Row,
    count: int = DEFAULT_RESULTS,
) -> list[Neighbour]:
    """Return the tracks closest to `seed`, excluding the seed itself."""
    by_row = {row["clap_index_row"]: row for row in _indexed_tracks(conn)}
    query = index.reconstruct(seed["clap_index_row"]).reshape(1, -1)
    # Search everything: a re-scan can leave rows that no longer map to a track.
    scores, rows = index.search(query, index.ntotal)

    results: list[Neighbour] = []
    for score, row in zip(scores[0], rows[0]):
        track = by_row.get(int(row))
        if track is None or track["track_id"] == seed["track_id"]:
            continue
        results.append(
            Neighbour(
                track_id=track["track_id"],
                title=track["title"],
                soundtrack=track["soundtrack"],
                source_label=track["source_label"],
                bpm=track["bpm"],
                similarity=float(score),
            )
        )
        if len(results) == count:
            break
    return results


def _indexed_tracks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT t.track_id, t.title, t.soundtrack, t.source_label, a.bpm,"
        " a.clap_index_row FROM tracks t JOIN audio_features a USING (track_id)"
        " WHERE a.clap_index_row IS NOT NULL ORDER BY t.track_id"
    ).fetchall()
