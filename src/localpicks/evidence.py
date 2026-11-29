"""Evidence records: everything the system knows about a track, as citable rows.

Each track's evidence is a list of rows in the `evidence` table:

- file_tag: title, composer, year, album and series or source game
- audio_feature: tempo, key, loudness, brightness, note density and the
  melodic/percussive balance, each with its percentile in the library
- zero_shot_tag: CLAP tags, written by `localpicks tag` and only read here
- neighbour: the track's cluster, and the CLAP tags shared by its nearest
  neighbours in MERT space

Neighbours come from MERT rather than CLAP so their tags are a second opinion,
not CLAP agreeing with itself. Other versions of the same song are left out of
the neighbours, since they would mostly echo the track's own tags.

`load_records` numbers each track's rows e1, e2, ... for the LLM prompt;
the numbering follows a fixed type order and then evidence_id, so it only
changes when the evidence itself does.
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from localpicks.zero_shot import EVIDENCE_TYPE as ZERO_SHOT_TYPE
from localpicks.zero_shot import display

FILE_TAG = "file_tag"
AUDIO_FEATURE = "audio_feature"
NEIGHBOUR = "neighbour"
BUILT_TYPES = (FILE_TAG, AUDIO_FEATURE, NEIGHBOUR)
TYPE_ORDER = (FILE_TAG, AUDIO_FEATURE, ZERO_SHOT_TYPE, NEIGHBOUR)

NEIGHBOURS = 10
# A tag must be on at least 4 of 10 neighbours, about four times the rate a
# single tag has across the library; at most 3 such tags per category.
MIN_NEIGHBOUR_SHARE = 0.4
NEIGHBOUR_TAGS_PER_CATEGORY = 3

FILE_FIELDS = (
    ("title", "title"),
    ("composer", "composer"),
    ("year", "year"),
    ("soundtrack", "album"),
    ("source_label", "series or source game"),
)

# column -> (name in the evidence, unit, word above the middle, word below)
FEATURES = {
    "bpm": ("tempo", "BPM", "faster", "slower"),
    "loudness": ("loudness", "dB", "louder", "quieter"),
    "spectral_centroid": ("brightness", "Hz spectral centroid", "brighter", "darker"),
    "onset_density": ("note density", "onsets per second", "busier", "sparser"),
    "harmonic_percussive_ratio": (
        "melodic/percussive balance", "harmonic-to-percussive ratio",
        "more melodic", "more percussive",
    ),
}  # fmt: skip


@dataclass(frozen=True)
class Item:
    evidence_id: int
    local_id: str  # e1, e2, ... within one track
    type: str
    value: str
    score: float | None

    @property
    def text(self) -> str:
        return render(self.type, self.value, self.score)


@dataclass(frozen=True)
class Record:
    track_id: int
    title: str
    items: list[Item]

    def lines(self) -> list[str]:
        return [f"[{item.local_id}] {item.text}" for item in self.items]

    def fingerprint(self) -> str:
        """Changes whenever the evidence the LLM would see changes."""
        return hashlib.sha256("\n".join(self.lines()).encode("utf-8")).hexdigest()[:16]

    def by_local_id(self) -> dict[str, Item]:
        return {item.local_id: item for item in self.items}


@dataclass(frozen=True)
class BuildReport:
    counts: Counter
    tracks: int
    without_zero_shot: int
    without_cluster: int


def render(kind: str, value: str, score: float | None) -> str:
    """The sentence the LLM sees for one evidence row."""
    if kind == ZERO_SHOT_TYPE:
        category, label = value.split(":", 1)
        return (
            f"CLAP audio tag, {category}: {display(label)} "
            f"({score:.1f} standard deviations above the library average)"
        )
    if kind == NEIGHBOUR and value.startswith("neighbour tag: "):
        category, label = value.removeprefix("neighbour tag: ").split(":", 1)
        shared = round(score * NEIGHBOURS)
        return (
            f"{shared} of its {NEIGHBOURS} most similar-sounding tracks have the "
            f"CLAP {category} tag: {display(label)}"
        )
    if kind == AUDIO_FEATURE and score is not None:
        name = value.split(":", 1)[0]
        _, _, higher, lower = next(f for f in FEATURES.values() if f[0] == name)
        word, share = (higher, score) if score >= 0.5 else (lower, 1 - score)
        return f"{value} ({word} than {share:.0%} of the library)"
    return value


def build(
    conn: sqlite3.Connection, track_ids: list[int], mert_vectors: np.ndarray
) -> BuildReport:
    """Replace every file_tag, audio_feature and neighbour row.

    `mert_vectors` are unit-length rows aligned with `track_ids`.
    Zero-shot rows are left alone; they belong to `localpicks tag`.
    """
    tracks = {r["track_id"]: r for r in conn.execute("SELECT * FROM tracks")}
    features = {r["track_id"]: r for r in conn.execute("SELECT * FROM audio_features")}
    clusters = {r["track_id"]: r for r in conn.execute("SELECT * FROM clusters")}
    cluster_sizes = Counter(r["cluster_id"] for r in clusters.values())
    tags: dict[int, list[str]] = defaultdict(list)
    for row in conn.execute(
        "SELECT track_id, value FROM evidence WHERE type = ? ORDER BY evidence_id",
        (ZERO_SHOT_TYPE,),
    ):
        tags[row["track_id"]].append(row["value"])

    percentiles = _percentiles(features)
    neighbours = nearest(track_ids, mert_vectors, tracks)

    rows: list[tuple[int, str, str, float | None]] = []
    for track_id in track_ids:
        track = tracks[track_id]
        for column, name in FILE_FIELDS:
            if track[column] not in (None, ""):
                rows.append((track_id, FILE_TAG, f"{name}: {track[column]}", None))

        feature = features[track_id]
        if feature["musical_key"] and feature["mode"]:
            rows.append(
                (track_id, AUDIO_FEATURE, f"key: {feature['musical_key']} {feature['mode']}", None)
            )
        for column, (name, unit, _, _) in FEATURES.items():
            if feature[column] is not None:
                rows.append((
                    track_id, AUDIO_FEATURE, f"{name}: {_number(feature[column], column)} {unit}",
                    percentiles[column][track_id],
                ))  # fmt: skip

        if track_id in clusters and clusters[track_id]["cluster_id"] != -1:
            item = clusters[track_id]
            rows.append((
                track_id, NEIGHBOUR,
                f"cluster: \"{item['cluster_name']}\" "
                f"(one of {cluster_sizes[item['cluster_id']]} tracks grouped by sound)",
                None,
            ))  # fmt: skip
        shared = Counter(tag for other in neighbours[track_id] for tag in tags.get(other, []))
        per_category: Counter = Counter()
        for tag, count in sorted(shared.items(), key=lambda kv: (-kv[1], kv[0])):
            share, category = count / NEIGHBOURS, tag.split(":", 1)[0]
            if share >= MIN_NEIGHBOUR_SHARE and per_category[category] < NEIGHBOUR_TAGS_PER_CATEGORY:
                per_category[category] += 1
                rows.append((track_id, NEIGHBOUR, f"neighbour tag: {tag}", share))

    placeholders = ", ".join("?" for _ in BUILT_TYPES)
    with conn:
        conn.execute(f"DELETE FROM evidence WHERE type IN ({placeholders})", BUILT_TYPES)
        conn.executemany(
            "INSERT INTO evidence (track_id, type, value, score) VALUES (?, ?, ?, ?)", rows
        )
    return BuildReport(
        counts=Counter(kind for _, kind, _, _ in rows) + Counter({ZERO_SHOT_TYPE: sum(
            len(tags.get(t, [])) for t in track_ids)}),
        tracks=len(track_ids),
        without_zero_shot=sum(not tags.get(t) for t in track_ids),
        without_cluster=sum(t not in clusters for t in track_ids),
    )  # fmt: skip


def nearest(
    track_ids: list[int], vectors: np.ndarray, tracks: dict[int, sqlite3.Row]
) -> dict[int, list[int]]:
    """The NEIGHBOURS most cosine-similar tracks, skipping the track itself,
    exact duplicates and other versions of the same song."""
    similarity = vectors @ vectors.T
    found = {}
    for row, track_id in enumerate(track_ids):
        me = tracks[track_id]
        picked = []
        for column in np.argsort(-similarity[row]):
            other = tracks[track_ids[column]]
            if other["track_id"] == track_id or other["file_hash"] == me["file_hash"]:
                continue
            if me["title_group"] and other["title_group"] == me["title_group"]:
                continue
            picked.append(other["track_id"])
            if len(picked) == NEIGHBOURS:
                break
        found[track_id] = picked
    return found


def load_records(conn: sqlite3.Connection, track_ids: list[int] | None = None) -> dict[int, Record]:
    titles = dict(conn.execute("SELECT track_id, title FROM tracks").fetchall())
    grouped: dict[int, list[sqlite3.Row]] = defaultdict(list)
    for row in conn.execute("SELECT * FROM evidence ORDER BY evidence_id"):
        grouped[row["track_id"]].append(row)
    wanted = track_ids if track_ids is not None else sorted(grouped)
    records = {}
    for track_id in wanted:
        rows = sorted(grouped.get(track_id, []), key=lambda r: TYPE_ORDER.index(r["type"]))
        items = [
            Item(r["evidence_id"], f"e{i}", r["type"], r["value"], r["score"])
            for i, r in enumerate(rows, start=1)
        ]
        records[track_id] = Record(track_id, titles[track_id], items)
    return records


def title_only(record: Record) -> Record:
    """The baseline's evidence: the title row alone."""
    title = next(i for i in record.items if i.type == FILE_TAG and i.value.startswith("title: "))
    return Record(record.track_id, record.title, [Item(title.evidence_id, "e1", FILE_TAG,
                                                       title.value, None)])  # fmt: skip


def write_csv(records: dict[int, Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "title", "local_id", "evidence_id", "type", "text"])
        for record in records.values():
            for item in record.items:
                writer.writerow([record.track_id, record.title, item.local_id,
                                 item.evidence_id, item.type, item.text])  # fmt: skip


def snapshot(record: Record) -> list[dict]:
    """A JSON-ready copy of what the LLM saw, kept with each cached answer."""
    return [
        {"id": i.local_id, "evidence_id": i.evidence_id, "type": i.type, "text": i.text}
        for i in record.items
    ]


def _percentiles(features: dict[int, sqlite3.Row]) -> dict[str, dict[int, float]]:
    """Share of the library strictly below each track, per feature."""
    found = {}
    for column in FEATURES:
        values = {t: r[column] for t, r in features.items() if r[column] is not None}
        ordered = np.sort(np.array(list(values.values()), dtype=float))
        found[column] = {
            t: float(np.searchsorted(ordered, v, side="left") / len(ordered))
            for t, v in values.items()
        }
    return found


def _number(value: float, column: str) -> str:
    if column in ("bpm", "spectral_centroid"):
        return f"{value:.0f}"
    if column == "loudness":
        return f"{value:.1f}"
    return f"{value:.2f}"
