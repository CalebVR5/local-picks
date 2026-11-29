"""Run clustering for each representation, score it, and write the results.

Silhouette is reported twice: in the 10-D UMAP space the clusters were found
in (which flatters them), and in the original embedding space under cosine.
Silhouettes from different spaces are not comparable; purity and NMI against
the weak labels are. Soundtrack purity is shown next to what putting every
track in one cluster would score, because high soundtrack purity is a warning
sign here, not a goal.
"""

from __future__ import annotations

import csv
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from localpicks import cluster, naming, zero_shot
from localpicks.evaluate import Representation

EXAMPLES_PER_CLUSTER = 5


@dataclass(frozen=True)
class ClusterScore:
    representation: str
    method: str
    setting: int
    clusters: int
    noise_share: float
    silhouette_reduced: float | None
    silhouette_original: float | None
    soundtrack_purity: float
    soundtrack_majority: float
    source_purity: float
    source_nmi: float


@dataclass
class ClusterRun:
    rep: Representation
    reduced: np.ndarray
    result: cluster.Clustering


def run(rep: Representation) -> ClusterRun:
    reduced = cluster.reduce(rep.vectors, cluster.CLUSTER_DIMENSIONS, min_dist=0.0)
    return ClusterRun(rep, reduced, cluster.choose_clustering(reduced))


def load_labels(conn: sqlite3.Connection, track_ids: list[int]) -> tuple[list, list]:
    rows = {
        r["track_id"]: r
        for r in conn.execute("SELECT track_id, soundtrack, source_label FROM tracks")
    }
    return (
        [rows[t]["soundtrack"] for t in track_ids],
        [rows[t]["source_label"] for t in track_ids],
    )


def score(
    name: str,
    method: str,
    setting: int,
    labels: np.ndarray,
    original: np.ndarray,
    reduced: np.ndarray | None,
    soundtracks: list,
    sources: list,
) -> ClusterScore:
    soundtrack_purity, _ = cluster.purity(labels, soundtracks)
    source_purity, _ = cluster.purity(labels, sources)
    known = [s for s in soundtracks if s is not None]
    return ClusterScore(
        representation=name,
        method=method,
        setting=setting,
        clusters=len(set(labels.tolist()) - {cluster.NOISE}),
        noise_share=float(np.mean(labels == cluster.NOISE)),
        silhouette_reduced=cluster.silhouette(reduced, labels) if reduced is not None else None,
        silhouette_original=cluster.silhouette(original, labels, metric="cosine"),
        soundtrack_purity=soundtrack_purity,
        soundtrack_majority=Counter(known).most_common(1)[0][1] / len(known),
        source_purity=source_purity,
        source_nmi=cluster.normalized_mutual_info(labels, sources),
    )


def score_run(item: ClusterRun, soundtracks: list, sources: list) -> ClusterScore:
    return score(
        item.rep.name,
        item.result.method,
        item.result.setting,
        item.result.labels,
        item.rep.vectors,
        item.reduced,
        soundtracks,
        sources,
    )


def name_run(
    conn: sqlite3.Connection, item: ClusterRun, scores: zero_shot.Scores | None = None
) -> dict[int, str]:
    features = _features(conn, item.rep.track_ids)
    labels = item.result.labels
    descriptors = {
        cid: naming.describe({k: v[labels == cid] for k, v in features.items()}, features)
        for cid in sorted(set(labels.tolist()) - {cluster.NOISE})
    }
    tags = zero_shot.cluster_tags(scores, item.rep.track_ids, labels) if scores else None
    names = naming.name_clusters(descriptors, tags)
    names[cluster.NOISE] = "Unclustered"
    return names


def store(
    conn: sqlite3.Connection, item: ClusterRun, names: dict[int, str], map_points: np.ndarray
) -> None:
    with conn:
        conn.execute("DELETE FROM clusters")
        conn.executemany(
            "INSERT INTO clusters (track_id, cluster_id, cluster_name, umap_x, umap_y)"
            " VALUES (?, ?, ?, ?, ?)",
            [
                (tid, int(cid), names[int(cid)], float(x), float(y))
                for tid, cid, (x, y) in zip(item.rep.track_ids, item.result.labels, map_points)
            ],
        )


def examples(item: ClusterRun) -> dict[int, list[int]]:
    """Track ids nearest each cluster's centre in the space it was found in."""
    found = {}
    for cid in sorted(set(item.result.labels.tolist()) - {cluster.NOISE}):
        members = np.flatnonzero(item.result.labels == cid)
        centre = item.reduced[members].mean(axis=0)
        order = np.argsort(np.linalg.norm(item.reduced[members] - centre, axis=1))
        found[cid] = [item.rep.track_ids[i] for i in members[order[:EXAMPLES_PER_CLUSTER]]]
    return found


def write_scores(rows: list[ClusterScore], path: Path) -> None:
    def fmt(value):
        return "" if value is None else f"{value:.4f}" if isinstance(value, float) else value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        fields = list(ClusterScore.__dataclass_fields__)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([fmt(getattr(row, f)) for f in fields])


def write_candidates(runs: list[ClusterRun], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["representation", "method", "setting", "clusters", "noise_share",
             "silhouette", "qualifies", "chosen"]
        )  # fmt: skip
        for item in runs:
            for c in item.result.candidates:
                chosen = (c.method, c.setting) == (item.result.method, item.result.setting)
                writer.writerow(
                    [item.rep.name, c.method, c.setting, c.clusters, f"{c.noise_share:.4f}",
                     "" if c.silhouette is None else f"{c.silhouette:.4f}", c.qualifies, chosen]
                )  # fmt: skip


def write_tracks(
    conn: sqlite3.Connection,
    item: ClusterRun,
    names: dict[int, str],
    map_points: np.ndarray,
    path: Path,
) -> None:
    info = {r["track_id"]: r for r in conn.execute(
        "SELECT track_id, title, soundtrack, source_label FROM tracks"
    )}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["track_id", "title", "soundtrack", "source_label", "cluster_id", "cluster_name",
             "map_x", "map_y"]
        )  # fmt: skip
        for tid, cid, (x, y) in zip(item.rep.track_ids, item.result.labels, map_points):
            row = info[tid]
            writer.writerow(
                [tid, row["title"], row["soundtrack"], row["source_label"], int(cid),
                 names[int(cid)], f"{x:.4f}", f"{y:.4f}"]
            )  # fmt: skip


def write_summary(
    conn: sqlite3.Connection, item: ClusterRun, names: dict[int, str], path: Path
) -> None:
    info = {r["track_id"]: r for r in conn.execute(
        "SELECT t.track_id, t.title, t.soundtrack, t.source_label, a.bpm, a.mode"
        " FROM tracks t JOIN audio_features a USING (track_id)"
    )}  # fmt: skip
    centres = examples(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["cluster_id", "name", "size", "median_bpm", "minor_share", "top_soundtrack",
             "top_soundtrack_share", "top_sources", "central_tracks"]
        )  # fmt: skip
        for cid, central in centres.items():
            members = [info[t] for t, c in zip(item.rep.track_ids, item.result.labels) if c == cid]
            soundtrack, count = Counter(m["soundtrack"] for m in members).most_common(1)[0]
            sources = Counter(m["source_label"] for m in members if m["source_label"])
            writer.writerow([
                cid, names[cid], len(members),
                f"{np.median([m['bpm'] for m in members]):.0f}",
                f"{np.mean([m['mode'] == 'minor' for m in members]):.2f}",
                soundtrack, f"{count / len(members):.2f}",
                "; ".join(f"{s} ({n})" for s, n in sources.most_common(3)),
                " | ".join(info[t]["title"] for t in central),
            ])  # fmt: skip


def write_listening_sheet(conn: sqlite3.Connection, item: ClusterRun, path: Path) -> bool:
    """A sheet for the "can a listener name it" test. Auto-names are left off
    so they cannot steer the listener. Never overwrites a started sheet."""
    if path.exists():
        return False
    info = {r["track_id"]: r for r in conn.execute("SELECT track_id, title, file_path FROM tracks")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cluster_id", "track_id", "title", "file_path", "listener_name", "nameable"])
        for cid, central in examples(item).items():
            for tid in central:
                writer.writerow([cid, tid, info[tid]["title"], info[tid]["file_path"], "", ""])
    return True


def plot_map(
    item: ClusterRun, names: dict[int, str], soundtracks: list, map_points: np.ndarray, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = item.result.labels
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 6.5))
    palette = plt.get_cmap("tab20")
    for index, cid in enumerate(sorted(set(labels.tolist()) - {cluster.NOISE})):
        mask = labels == cid
        left.scatter(*map_points[mask].T, s=6, color=palette(index % 20), label=names[cid])
    noise = labels == cluster.NOISE
    if noise.any():
        left.scatter(*map_points[noise].T, s=4, color="#cccccc", label="Unclustered")
    left.legend(fontsize=7, markerscale=2.5, loc="center left", bbox_to_anchor=(-0.62, 0.5))
    left.set_title(f"{item.rep.name} clusters ({item.result.method}, {item.result.setting})")

    colours = {"Mario Kart World: Unofficial Soundtrack": "#c0703a",
               "Super Smash Bros. Anthology": "#3b6ea5"}  # fmt: skip
    for soundtrack, colour in colours.items():
        mask = np.array([s == soundtrack for s in soundtracks])
        right.scatter(*map_points[mask].T, s=6, color=colour, label=soundtrack)
    right.legend(fontsize=8, markerscale=2.5)
    right.set_title("Same map, coloured by soundtrack")
    for axes in (left, right):
        axes.set_xticks([])
        axes.set_yticks([])
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _features(conn: sqlite3.Connection, track_ids: list[int]) -> dict[str, np.ndarray]:
    rows = {r["track_id"]: r for r in conn.execute("SELECT * FROM audio_features")}
    ordered = [rows[t] for t in track_ids]
    found = {f: np.array([r[f] for r in ordered], dtype=float) for f in naming.WORDS}
    found["minor"] = np.array([r["mode"] == "minor" for r in ordered], dtype=float)
    return found


@dataclass(frozen=True)
class ListeningResult:
    cluster_id: int
    listener_name: str
    nameable: bool
    tracks: int


def score_listening_sheet(path: Path) -> list[ListeningResult]:
    """One result per cluster. A cluster counts as nameable only when every
    listened track is marked yes; its name is the one written most often."""
    from collections import Counter, defaultdict

    rows = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if (row.get("nameable") or "").strip():
                rows[int(row["cluster_id"])].append(row)
    results = []
    for cid, group in sorted(rows.items()):
        names = Counter(r["listener_name"].strip() for r in group if r["listener_name"].strip())
        results.append(ListeningResult(
            cid, names.most_common(1)[0][0] if names else "",
            all(r["nameable"].strip().lower() in ("yes", "y") for r in group), len(group)))  # fmt: skip
    return results


def write_listening_score(results: list[ListeningResult], auto_names: dict[int, str],
                          path: Path) -> None:  # fmt: skip
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cluster_id", "auto_name", "listener_name", "nameable", "tracks"])
        for r in results:
            writer.writerow([r.cluster_id, auto_names.get(r.cluster_id, ""), r.listener_name,
                             "yes" if r.nameable else "no", r.tracks])  # fmt: skip
