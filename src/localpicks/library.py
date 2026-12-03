"""Everything the recommender needs about the library, loaded once.

`load_library` reads the tracks, features, clusters and enrichment from SQLite
and both audio embeddings from the cache, aligned row by row. Recommending,
the preference model and the UI all work from this one in-memory copy.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from localpicks.store import (
    CLAP_MODEL_ID,
    MERT_MODEL_ID,
    SearchError,
    embedding_path,
    load_embedding,
)

# Enrichment runs in order of preference: the 7B answer when there is one.
ENRICHMENT_RUNS = (("qwen2.5:7b", "evidence-v1"), ("qwen2.5:3b", "evidence-v1"))
# Audio features compared for texture, in the order of `Library.features`.
FEATURE_COLUMNS = ("loudness", "spectral_centroid", "onset_density", "harmonic_percussive_ratio")
ENERGY_LEVELS = ("low", "medium", "high")


@dataclass
class Track:
    track_id: int
    title: str
    composer: str | None
    soundtrack: str | None
    source_label: str | None
    year: int | None
    duration_seconds: float
    title_group: str
    bpm: float | None
    musical_key: str | None
    mode: str | None
    cluster_id: int
    umap_x: float
    umap_y: float
    moods: list[str] = field(default_factory=list)
    energy: str | None = None
    style: str | None = None
    instrumentation: list[str] = field(default_factory=list)
    description: str | None = None
    zero_shot: list[str] = field(default_factory=list)  # "mood:calm", "style:funk", ...
    file_path: str = ""   # relative to the library folder
    file_hash: str = ""

    def tags(self) -> set[str]:
        """Descriptive tags from the LLM and zero-shot tagging, prefixed by kind."""
        out = {f"mood:{m}" for m in self.moods}
        out |= {f"instrument:{i}" for i in self.instrumentation}
        if self.style:
            out.add(f"style:{self.style}")
        if self.energy:
            out.add(f"energy:{self.energy}")
        out |= set(self.zero_shot)
        return {t for t in out if not t.endswith(":unknown")}


@dataclass
class Library:
    tracks: list[Track]
    clap: np.ndarray         # (n, d) unit rows, aligned with tracks
    mert: np.ndarray         # (n, d) unit rows
    features: np.ndarray     # (n, len(FEATURE_COLUMNS)) standardized, NaN filled with 0
    cluster_names: dict[int, str]
    _row: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._row = {t.track_id: i for i, t in enumerate(self.tracks)}

    def __len__(self) -> int:
        return len(self.tracks)

    def row(self, track_id: int) -> int:
        try:
            return self._row[track_id]
        except KeyError:
            raise SearchError(f"Track {track_id} is not in the library.") from None

    def track(self, track_id: int) -> Track:
        return self.tracks[self.row(track_id)]

    def __contains__(self, track_id: int) -> bool:
        return track_id in self._row


def load_library(
    conn: sqlite3.Connection,
    cache_dir: Path,
    cluster_names: dict[int, str] | None = None,
) -> Library:
    """Load every track that has features, a cluster and both embeddings.

    `cluster_names` overrides the stored auto-names (for example with the
    names a listener gave each cluster).
    """
    rows = conn.execute(
        "SELECT t.track_id, t.title, t.composer, t.soundtrack, t.source_label, t.year,"
        " t.duration_seconds, t.title_group, t.file_path, t.file_hash, a.bpm, a.musical_key, a.mode,"
        " a.loudness, a.spectral_centroid, a.onset_density, a.harmonic_percussive_ratio,"
        " c.cluster_id, c.cluster_name, c.umap_x, c.umap_y"
        " FROM tracks t JOIN audio_features a USING (track_id)"
        " JOIN clusters c USING (track_id) ORDER BY t.track_id"
    ).fetchall()
    enrichment = _load_enrichment(conn)
    zero_shot = _load_zero_shot(conn)

    tracks, clap, mert, feats = [], [], [], []
    names: dict[int, str] = {}
    for row in rows:
        clap_path = embedding_path(cache_dir, CLAP_MODEL_ID, row["file_hash"])
        mert_path = embedding_path(cache_dir, MERT_MODEL_ID, row["file_hash"])
        if not (clap_path.exists() and mert_path.exists()):
            continue
        clap.append(load_embedding(clap_path))
        mert.append(load_embedding(mert_path))
        feats.append([row[c] if row[c] is not None else np.nan for c in FEATURE_COLUMNS])
        names.setdefault(row["cluster_id"], row["cluster_name"] or f"Cluster {row['cluster_id']}")
        e = enrichment.get(row["track_id"], {})
        tracks.append(Track(
            track_id=row["track_id"],
            title=row["title"] or "Untitled",
            composer=row["composer"],
            soundtrack=row["soundtrack"],
            source_label=row["source_label"],
            year=row["year"],
            duration_seconds=row["duration_seconds"] or 0.0,
            title_group=row["title_group"] or f"solo-{row['track_id']}",
            bpm=row["bpm"],
            musical_key=row["musical_key"],
            mode=row["mode"],
            cluster_id=row["cluster_id"],
            umap_x=row["umap_x"] or 0.0,
            umap_y=row["umap_y"] or 0.0,
            moods=e.get("moods", []),
            energy=e.get("energy"),
            style=e.get("style"),
            instrumentation=e.get("instrumentation", []),
            description=e.get("description"),
            zero_shot=zero_shot.get(row["track_id"], []),
            file_path=row["file_path"],
            file_hash=row["file_hash"],
        ))
    if len(tracks) < 2:
        raise SearchError(
            "Fewer than two tracks have features, a cluster and both embeddings. "
            "Run `localpicks features`, `cluster` first."
        )
    if cluster_names:
        names.update({cid: name for cid, name in cluster_names.items() if cid in names})
    return Library(
        tracks=tracks,
        clap=np.stack(clap),
        mert=np.stack(mert),
        features=_standardize(np.array(feats, dtype=np.float64)),
        cluster_names=names,
    )


def _standardize(matrix: np.ndarray) -> np.ndarray:
    mean = np.nanmean(matrix, axis=0)
    spread = np.nanstd(matrix, axis=0)
    spread[~np.isfinite(spread) | (spread == 0)] = 1.0
    out = (matrix - mean) / spread
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def _load_enrichment(conn: sqlite3.Connection) -> dict[int, dict]:
    """The preferred enrichment answer per track, with `unknown` values dropped."""
    out: dict[int, dict] = {}
    for model, version in ENRICHMENT_RUNS:
        rows = conn.execute(
            "SELECT track_id, moods, energy, style, instrumentation, description"
            " FROM enrichment WHERE model = ? AND prompt_version = ?",
            (model, version),
        ).fetchall()
        for row in rows:
            if row["track_id"] in out:
                continue
            out[row["track_id"]] = {
                "moods": _known(_json_list(row["moods"])),
                "energy": row["energy"] if row["energy"] in ENERGY_LEVELS else None,
                "style": row["style"] if row["style"] and row["style"] != "unknown" else None,
                "instrumentation": _known(_json_list(row["instrumentation"])),
                "description": row["description"],
            }
    return out


def _load_zero_shot(conn: sqlite3.Connection) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for row in conn.execute(
        "SELECT track_id, value FROM evidence WHERE type = 'zero_shot_tag' ORDER BY evidence_id"
    ):
        out.setdefault(row["track_id"], []).append(row["value"])
    return out


def _json_list(text: str | None) -> list[str]:
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return []
    return [str(v) for v in value] if isinstance(value, list) else []


def _known(values: list[str]) -> list[str]:
    return [v for v in values if v and v != "unknown"]
