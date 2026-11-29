"""Same-song recall: do versions of a song sit near each other?

For every track in a title group, take its 10 nearest neighbours among all
indexed tracks (itself excluded) and count how many of its group-mates appear.
Recall@10 divides by min(group-mates, 10), so a group larger than 11 can still
score 1.0. Each representation is compared with what random ranking would score.
"""

from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from localpicks.store import SearchError, embedding_path, load_embedding

K = 10
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 565


@dataclass(frozen=True)
class Representation:
    name: str
    track_ids: list[int]
    vectors: np.ndarray  # unit-length rows, aligned with track_ids


@dataclass(frozen=True)
class QueryResult:
    track_id: int
    group: str
    mates: int
    hits: int

    @property
    def recall(self) -> float:
        return self.hits / min(self.mates, K)


@dataclass(frozen=True)
class Summary:
    name: str
    queries: int
    groups: int
    recall: float
    recall_low: float
    recall_high: float
    hit_rate: float


@dataclass(frozen=True)
class Agreement:
    """How often a track's nearest neighbour shares a weak label."""

    name: str
    label: str
    queries: int
    accuracy: float
    chance: float


def load_model(
    conn: sqlite3.Connection,
    cache_dir: Path,
    model_id: str,
    name: str,
    layer: int | None = None,
) -> Representation:
    """Cached embeddings for every indexed track; all must exist."""
    rows = _indexed_rows(conn)
    paths = [embedding_path(cache_dir, model_id, row["file_hash"]) for row in rows]
    missing = sum(not path.exists() for path in paths)
    if missing:
        raise SearchError(
            f"{missing} of {len(rows)} tracks have no {name} embedding. "
            "Run `localpicks features` for that model."
        )
    vectors = np.stack([load_embedding(path, layer) for path in paths])
    return Representation(name, [row["track_id"] for row in rows], vectors)


def layer_count(cache_dir: Path, model_id: str, conn: sqlite3.Connection) -> int:
    first = _indexed_rows(conn)[0]
    return int(np.load(embedding_path(cache_dir, model_id, first["file_hash"])).shape[0])


def load_mfcc(conn: sqlite3.Connection) -> Representation:
    """MFCC mean and variance, standardized per dimension, then cosine."""
    rows = _indexed_rows(conn)
    matrix = np.stack([np.frombuffer(row["mfcc_vector"], dtype=np.float32) for row in rows])
    spread = matrix.std(axis=0)
    spread[spread == 0] = 1.0
    standardized = (matrix - matrix.mean(axis=0)) / spread
    return Representation("MFCC", [row["track_id"] for row in rows], _unit(standardized))


def load_groups(conn: sqlite3.Connection) -> dict[int, str]:
    """Map track_id to title group, for groups with at least two tracks."""
    rows = conn.execute(
        "SELECT track_id, title_group FROM tracks WHERE title_group IN"
        " (SELECT title_group FROM tracks WHERE title_group IS NOT NULL"
        "  GROUP BY title_group HAVING COUNT(*) > 1)"
    ).fetchall()
    return {row["track_id"]: row["title_group"] for row in rows}


def same_song_queries(rep: Representation, groups: dict[int, str]) -> list[QueryResult]:
    position = {track_id: index for index, track_id in enumerate(rep.track_ids)}
    present = {tid: group for tid, group in groups.items() if tid in position}
    members: dict[str, set[int]] = defaultdict(set)
    for track_id, group in present.items():
        members[group].add(track_id)

    similarity = rep.vectors @ rep.vectors.T
    np.fill_diagonal(similarity, -np.inf)
    count = min(K, len(rep.track_ids) - 1)

    results = []
    for track_id, group in sorted(present.items()):
        mates = members[group] - {track_id}
        if not mates:
            continue
        row = similarity[position[track_id]]
        top = np.argpartition(-row, count - 1)[:count]
        found = {rep.track_ids[index] for index in top}
        results.append(QueryResult(track_id, group, len(mates), len(found & mates)))
    return results


def neighbour_agreement(
    rep: Representation,
    labels: dict[int, str],
    label_name: str,
    groups: dict[int, str],
    within: dict[int, str] | None = None,
) -> Agreement:
    """Share of tracks whose nearest labelled neighbour has the same label.

    Versions of the same song are never counted as neighbours, since they
    share a label trivially. With `within`, neighbours must also share that key
    (for example, the soundtrack), so the score is not just soundtrack
    separation. Chance is the share of eligible neighbours with the same label.
    """
    keep = [i for i, tid in enumerate(rep.track_ids) if tid in labels]
    ids = [rep.track_ids[i] for i in keep]
    vectors = rep.vectors[keep]
    label = np.array([labels[tid] for tid in ids])
    group = np.array([groups.get(tid, f"solo-{tid}") for tid in ids])
    scope = np.array([within[tid] if within else "" for tid in ids])

    similarity = vectors @ vectors.T
    hits, chances = [], []
    for i in range(len(ids)):
        eligible = (scope == scope[i]) & (group != group[i])
        eligible[i] = False
        if not eligible.any():
            continue
        same = label == label[i]
        row = np.where(eligible, similarity[i], -np.inf)
        hits.append(bool(same[int(np.argmax(row))]))
        chances.append(float(same[eligible].mean()))
    return Agreement(rep.name, label_name, len(hits), float(np.mean(hits)), float(np.mean(chances)))


def write_agreement_csv(rows: list[Agreement], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["representation", "label", "queries", "nn_accuracy", "chance"])
        for row in rows:
            writer.writerow(
                [row.name, row.label, row.queries, f"{row.accuracy:.4f}", f"{row.chance:.4f}"]
            )


def write_layer_csv(rows: list[Summary], path: Path) -> None:
    """Per-layer MERT recall. A diagnostic only: picking the best layer here
    would tune on the test set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "recall_at_10", "ci95_low", "ci95_high"])
        for row in rows:
            writer.writerow(
                [row.name, f"{row.recall:.4f}", f"{row.recall_low:.4f}", f"{row.recall_high:.4f}"]
            )


def random_recall(results: list[QueryResult], library_size: int) -> float:
    """Expected recall@10 if neighbours were drawn at random."""
    others = library_size - 1
    return float(
        np.mean([min(K, others) * r.mates / others / min(r.mates, K) for r in results])
    )


def summarize(name: str, results: list[QueryResult]) -> Summary:
    recalls = np.array([r.recall for r in results])
    low, high = _group_bootstrap(results, recalls)
    return Summary(
        name=name,
        queries=len(results),
        groups=len({r.group for r in results}),
        recall=float(recalls.mean()),
        recall_low=low,
        recall_high=high,
        hit_rate=float(np.mean([r.hits > 0 for r in results])),
    )


def paired_difference(
    first: list[QueryResult], second: list[QueryResult]
) -> tuple[float, float, float]:
    """Mean of first minus second recall, with a 95% interval over groups."""
    by_id = {r.track_id: r for r in second}
    paired = [(r, by_id[r.track_id]) for r in first if r.track_id in by_id]
    differences = np.array([a.recall - b.recall for a, b in paired])
    low, high = _group_bootstrap([a for a, _ in paired], differences)
    return float(differences.mean()), low, high


def write_summary_csv(rows: list[Summary], random_score: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["representation", "queries", "groups", "recall_at_10",
             "ci95_low", "ci95_high", "hit_rate_at_10"]
        )  # fmt: skip
        for row in rows:
            writer.writerow(
                [row.name, row.queries, row.groups, f"{row.recall:.4f}",
                 f"{row.recall_low:.4f}", f"{row.recall_high:.4f}", f"{row.hit_rate:.4f}"]
            )  # fmt: skip
        writer.writerow(["Random", rows[0].queries, rows[0].groups, f"{random_score:.4f}", "", "", ""])


def write_per_track_csv(
    conn: sqlite3.Connection, results: dict[str, list[QueryResult]], path: Path
) -> None:
    titles = dict(conn.execute("SELECT track_id, title FROM tracks").fetchall())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["representation", "track_id", "title", "title_group", "mates", "hits", "recall_at_10"])
        for name, items in results.items():
            for r in items:
                writer.writerow(
                    [name, r.track_id, titles[r.track_id], r.group, r.mates, r.hits, f"{r.recall:.4f}"]
                )


def plot_recall(rows: list[Summary], random_score: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [row.name for row in rows] + ["Random"]
    values = [row.recall for row in rows] + [random_score]
    lower = [row.recall - row.recall_low for row in rows] + [0]
    upper = [row.recall_high - row.recall for row in rows] + [0]

    fixed = {"CLAP": "#3b6ea5", "MERT": "#c0703a", "MFCC": "#a5a5a5", "Random": "#d9d9d9"}
    colors = [fixed.get(name, "#5a9a68") for name in names]
    figure, axes = plt.subplots(figsize=(1.4 * len(names) + 1.5, 3.5))
    axes.bar(names, values, yerr=[lower, upper], capsize=6, color=colors)
    axes.set_ylabel("Same-song recall@10")
    axes.set_ylim(0, 1)
    axes.set_title(f"Same-song recall ({rows[0].queries} tracks, {rows[0].groups} groups)")
    for index, value in enumerate(values):
        axes.text(index, value + upper[index] + 0.03, f"{value:.2f}", ha="center")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _indexed_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    rows = conn.execute(
        "SELECT t.track_id, t.file_hash, a.mfcc_vector FROM tracks t"
        " JOIN audio_features a USING (track_id)"
        " WHERE a.mfcc_vector IS NOT NULL ORDER BY t.track_id"
    ).fetchall()
    if len(rows) < 2:
        raise SearchError("Need features for at least two tracks. Run `localpicks features`.")
    return rows


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def _group_bootstrap(results: list[QueryResult], values: np.ndarray) -> tuple[float, float]:
    """95% interval resampling whole groups, since versions of a song are not independent."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, result in enumerate(results):
        by_group[result.group].append(index)
    groups = list(by_group.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_SAMPLES):
        picks = rng.integers(0, len(groups), len(groups))
        indices = [i for pick in picks for i in groups[pick]]
        means.append(values[indices].mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
