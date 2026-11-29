import numpy as np
import pytest

from localpicks import cluster
from localpicks.naming import Descriptor, describe, name_clusters


def blobs(count, per_blob=30, spread=0.05, dims=10, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(count, dims)) * 10
    points = np.concatenate([c + rng.normal(scale=spread, size=(per_blob, dims)) for c in centres])
    return points.astype(np.float32), np.repeat(np.arange(count), per_blob)


def test_well_separated_blobs_are_found_by_hdbscan():
    points, truth = blobs(12)

    result = cluster.choose_clustering(points)

    assert result.method.startswith("hdbscan")
    assert result.clusters == 12
    assert cluster.purity(result.labels, [str(t) for t in truth])[0] == 1.0


def test_shapeless_data_falls_back_to_kmeans():
    # One uniform cloud: HDBSCAN cannot split it into 10+ dense clusters.
    points = np.random.default_rng(1).uniform(size=(400, 10)).astype(np.float32)

    result = cluster.choose_clustering(points)

    assert result.method == "kmeans"
    assert cluster.MIN_CLUSTERS <= result.clusters <= cluster.MAX_CLUSTERS
    assert result.noise_share == 0.0
    assert any(c.method.startswith("hdbscan") for c in result.candidates)


def test_purity_skips_noise_and_unlabelled_tracks():
    labels = np.array([0, 0, 0, 1, 1, cluster.NOISE])
    truth = ["a", "a", "b", "c", None, "a"]

    value, counted = cluster.purity(labels, truth)

    assert counted == 4
    assert value == pytest.approx(3 / 4)


def test_silhouette_needs_two_clusters_and_ignores_noise():
    points = np.array([[0, 0], [0, 0.1], [5, 5], [5, 5.1], [100, 100]], dtype=np.float32)

    assert cluster.silhouette(points, np.array([0, 0, 0, 0, cluster.NOISE])) is None
    with_noise = cluster.silhouette(points, np.array([0, 0, 1, 1, cluster.NOISE]))
    assert with_noise == pytest.approx(cluster.silhouette(points[:4], np.array([0, 0, 1, 1])))


def library_features(size=100):
    rng = np.random.default_rng(2)
    features = {
        name: rng.uniform(size=size)
        for name in ("bpm", "spectral_centroid", "onset_density", "harmonic_percussive_ratio", "loudness")
    }
    features["minor"] = (rng.uniform(size=size) < 0.5).astype(float)
    return features


def test_describe_puts_the_most_unusual_feature_first():
    library = library_features()
    members = {name: values[:10].copy() for name, values in library.items()}
    members["bpm"] = np.full(10, library["bpm"].max())  # far faster than the library
    members["spectral_centroid"] = np.full(10, library["spectral_centroid"].min())

    ranked = describe(members, library)

    assert {ranked[0].word, ranked[1].word} == {"fast", "dark"}
    assert ranked[0].strength >= ranked[-1].strength


def test_names_are_unique_even_with_words_reordered():
    def d(*words):
        return [Descriptor(w, 0.5 - i * 0.1) for i, w in enumerate(words)]

    names = name_clusters({
        0: d("busy", "percussive", "slow"),
        1: d("percussive", "busy", "loud"),
        2: d("busy", "percussive", "slow"),
    })  # fmt: skip

    assert names[0] == "Busy, percussive"
    assert names[1] == "Percussive, busy, loud"
    assert names[2].startswith("Busy, percussive, slow")
    assert len(set(names.values())) == 3
