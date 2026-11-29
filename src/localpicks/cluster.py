"""Group tracks into clusters: UMAP to 10 dimensions, then HDBSCAN.

Settings are chosen without the weak labels. Each HDBSCAN setting is a
candidate if it gives MIN_CLUSTERS to MAX_CLUSTERS clusters and marks at most
MAX_NOISE of tracks as noise; the candidate with the best silhouette wins. If
none qualifies, k-means runs instead, with k chosen the same way. Soundtrack
and franchise labels are only used afterwards, to measure the result.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

SEED = 565
CLUSTER_DIMENSIONS = 10
UMAP_NEIGHBOURS = 15
MAX_NOISE = 0.20
# A listener must be able to sample 10 clusters, and more than 40 is too many
# to name or show on a map.
MIN_CLUSTERS = 10
MAX_CLUSTERS = 40
MIN_CLUSTER_SIZES = (8, 10, 15, 20, 25, 30, 40)
# "eom" favours a few large clusters, "leaf" many small ones; both are tried.
SELECTION_METHODS = ("eom", "leaf")
KMEANS_SIZES = tuple(range(MIN_CLUSTERS, MAX_CLUSTERS + 1, 2))
NOISE = -1


@dataclass(frozen=True)
class Candidate:
    method: str  # "hdbscan-eom", "hdbscan-leaf" or "kmeans"
    setting: int  # min_cluster_size for HDBSCAN, k for k-means
    clusters: int
    noise_share: float
    silhouette: float | None

    @property
    def qualifies(self) -> bool:
        return (
            self.silhouette is not None
            and MIN_CLUSTERS <= self.clusters <= MAX_CLUSTERS
            and self.noise_share <= MAX_NOISE
        )


@dataclass(frozen=True)
class Clustering:
    labels: np.ndarray  # one per track, NOISE for HDBSCAN noise
    method: str
    setting: int
    candidates: list[Candidate]

    @property
    def clusters(self) -> int:
        return len(set(self.labels.tolist()) - {NOISE})

    @property
    def noise_share(self) -> float:
        return float(np.mean(self.labels == NOISE))


def reduce(vectors: np.ndarray, dimensions: int, min_dist: float) -> np.ndarray:
    """UMAP on cosine distance, fixed seed so runs repeat exactly."""
    import umap

    reducer = umap.UMAP(
        n_components=dimensions,
        n_neighbors=UMAP_NEIGHBOURS,
        min_dist=min_dist,
        metric="cosine",
        random_state=SEED,
    )
    return reducer.fit_transform(vectors).astype(np.float32)


def silhouette(points: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float | None:
    """Silhouette over clustered tracks only; None if fewer than two clusters."""
    from sklearn.metrics import silhouette_score

    kept = labels != NOISE
    if len(set(labels[kept].tolist())) < 2:
        return None
    return float(silhouette_score(points[kept], labels[kept], metric=metric))


def choose_clustering(reduced: np.ndarray) -> Clustering:
    from sklearn.cluster import HDBSCAN

    candidates, labelings = [], {}
    for selection in SELECTION_METHODS:
        for size in MIN_CLUSTER_SIZES:
            method = f"hdbscan-{selection}"
            labels = HDBSCAN(
                min_cluster_size=size, cluster_selection_method=selection, copy=True
            ).fit_predict(reduced)
            candidates.append(_candidate(method, size, reduced, labels))
            labelings[(method, size)] = labels

    if not any(c.qualifies for c in candidates):
        for k in KMEANS_SIZES:
            labels = kmeans(reduced, k)
            candidates.append(_candidate("kmeans", k, reduced, labels))
            labelings[("kmeans", k)] = labels

    qualified = [c for c in candidates if c.qualifies]
    best = max(qualified, key=lambda c: c.silhouette)
    return Clustering(labelings[(best.method, best.setting)], best.method, best.setting, candidates)


def kmeans(points: np.ndarray, k: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(points)


def purity(labels: np.ndarray, truth: list[str | None]) -> tuple[float, int]:
    """Share of labelled, clustered tracks whose cluster's majority label they
    carry. Returns (purity, tracks counted)."""
    by_cluster: dict[int, Counter] = {}
    for cluster, label in zip(labels.tolist(), truth):
        if cluster == NOISE or label is None:
            continue
        by_cluster.setdefault(cluster, Counter())[label] += 1
    counted = sum(sum(c.values()) for c in by_cluster.values())
    if not counted:
        return 0.0, 0
    majority = sum(c.most_common(1)[0][1] for c in by_cluster.values())
    return majority / counted, counted


def normalized_mutual_info(labels: np.ndarray, truth: list[str | None]) -> float:
    from sklearn.metrics import normalized_mutual_info_score

    pairs = [(c, t) for c, t in zip(labels.tolist(), truth) if c != NOISE and t is not None]
    return float(normalized_mutual_info_score([t for _, t in pairs], [c for c, _ in pairs]))


def _candidate(method: str, setting: int, reduced: np.ndarray, labels: np.ndarray) -> Candidate:
    clusters = len(set(labels.tolist()) - {NOISE})
    return Candidate(
        method=method,
        setting=setting,
        clusters=clusters,
        noise_share=float(np.mean(labels == NOISE)),
        silhouette=silhouette(reduced, labels),
    )
