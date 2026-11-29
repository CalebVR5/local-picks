"""Zero-shot mood, style and instrument tags from CLAP's shared audio-text space.

Raw CLAP cosines carry a strong per-prompt bias: on this library "steel drums"
was the top instrument for 46% of tracks. So each prompt's scores are
standardized across the library (a z-score), and a track gets a tag when it
scores well above the library on that prompt: z >= TAG_THRESHOLD, at most
TAGS_PER_CATEGORY per category. Tags are therefore relative to this library.
Raw scores are kept too, so the hand-label check can compare both rankings.
"""

from __future__ import annotations

import csv
import sqlite3
import tomllib
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

CATEGORIES = ("mood", "style", "instrument")
TAG_THRESHOLD = 1.0
TAGS_PER_CATEGORY = 3
EVIDENCE_TYPE = "zero_shot_tag"


@dataclass(frozen=True)
class PromptSet:
    version: str
    categories: list[str]  # one per prompt
    labels: list[str]
    prompts: list[str]


@dataclass(frozen=True)
class Tag:
    category: str
    label: str
    raw: float
    z: float

    @property
    def value(self) -> str:
        return f"{self.category}:{self.label}"


@dataclass(frozen=True)
class Scores:
    version: str
    track_ids: list[int]
    categories: list[str]
    labels: list[str]
    raw: np.ndarray  # tracks x prompts, cosine

    @property
    def z(self) -> np.ndarray:
        return standardize(self.raw)


def load_prompts(text: str | None = None) -> PromptSet:
    if text is None:
        text = resources.files("localpicks").joinpath("zero_shot_prompts.toml").read_text("utf-8")
    data = tomllib.loads(text)
    categories, labels, prompts = [], [], []
    for category in CATEGORIES:
        for label, prompt in data[category].items():
            categories.append(category)
            labels.append(label)
            prompts.append(prompt)
    return PromptSet(data["version"], categories, labels, prompts)


def standardize(raw: np.ndarray) -> np.ndarray:
    spread = raw.std(axis=0)
    spread[spread == 0] = 1.0
    return (raw - raw.mean(axis=0)) / spread


def select_tags(scores: Scores) -> list[list[Tag]]:
    """Per track, the strongest tags in each category above the threshold."""
    z = scores.z
    categories = np.array(scores.categories)
    found = []
    for row in range(len(scores.track_ids)):
        tags = []
        for category in CATEGORIES:
            columns = np.flatnonzero(categories == category)
            ranked = columns[np.argsort(-z[row, columns])][:TAGS_PER_CATEGORY]
            tags += [
                Tag(category, scores.labels[c], float(scores.raw[row, c]), float(z[row, c]))
                for c in ranked
                if z[row, c] >= TAG_THRESHOLD
            ]
        found.append(tags)
    return found


def display(label: str) -> str:
    return label.replace("_", " ")


def save_scores(scores: Scores, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        version=scores.version,
        track_ids=np.array(scores.track_ids),
        categories=np.array(scores.categories),
        labels=np.array(scores.labels),
        raw=scores.raw,
    )


def load_scores(path: Path) -> Scores | None:
    if not path.exists():
        return None
    data = np.load(path)
    return Scores(
        str(data["version"]),
        data["track_ids"].tolist(),
        data["categories"].tolist(),
        data["labels"].tolist(),
        data["raw"],
    )


def store_tags(conn: sqlite3.Connection, scores: Scores, tags: list[list[Tag]]) -> int:
    """Replace every zero-shot evidence row; the score column holds the z-score."""
    rows = [
        (track_id, EVIDENCE_TYPE, tag.value, tag.z)
        for track_id, track_tags in zip(scores.track_ids, tags)
        for tag in track_tags
    ]
    with conn:
        conn.execute("DELETE FROM evidence WHERE type = ?", (EVIDENCE_TYPE,))
        conn.executemany(
            "INSERT INTO evidence (track_id, type, value, score) VALUES (?, ?, ?, ?)", rows
        )
    return len(rows)


def write_tags_csv(
    conn: sqlite3.Connection, scores: Scores, tags: list[list[Tag]], path: Path
) -> None:
    titles = dict(conn.execute("SELECT track_id, title FROM tracks").fetchall())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "title", *CATEGORIES])
        for track_id, track_tags in zip(scores.track_ids, tags):
            writer.writerow([
                track_id, titles[track_id],
                *["; ".join(f"{display(t.label)} ({t.z:.1f})" for t in track_tags
                            if t.category == c) for c in CATEGORIES],
            ])  # fmt: skip


def tag_counts(tags: list[list[Tag]]) -> Counter:
    return Counter(tag.value for track_tags in tags for tag in track_tags)


def cluster_tags(
    scores: Scores, track_ids: list[int], labels: np.ndarray
) -> dict[int, list[tuple[str, str]]]:
    """For each cluster, (category, label) ordered by the members' mean z-score."""
    position = {tid: i for i, tid in enumerate(scores.track_ids)}
    z = scores.z
    ranked = {}
    for cid in sorted(set(labels.tolist()) - {-1}):
        rows = [position[t] for t, c in zip(track_ids, labels) if c == cid and t in position]
        if not rows:
            continue
        means = z[rows].mean(axis=0)
        ranked[cid] = [
            (scores.categories[i], display(scores.labels[i])) for i in np.argsort(-means)
        ]
    return ranked
