import csv
import json

import numpy as np
import pytest

from localpicks.cli import main
from localpicks.db import connect, init_db
from localpicks.feedback import (
    export_logs,
    load_ratings,
    log_request,
    record_rating,
    request_ratings,
)
from localpicks.hybrid import (
    COMPONENTS,
    PRIOR_WEIGHTS,
    HybridIndex,
    _key_score,
    _percentile,
    _tempo_score,
)
from localpicks.library import load_library
from localpicks.preference import (
    REFIT_EVERY,
    Rating,
    fit_preferences,
    ratings_for_refit,
)
from localpicks.store import CLAP_MODEL_ID, MERT_MODEL_ID, embedding_path

N_CLUSTERS = 3
PER_CLUSTER = 8
KEYS = ["C", "G", "A", "F"]


def _vector(rng, cluster, dims=6):
    centre = np.zeros(dims)
    centre[cluster] = 3.0
    v = centre + rng.normal(0, 1, dims)
    return (v / np.linalg.norm(v)).astype(np.float32)


def build_library(conn, cache):
    """24 tracks in 3 clusters; tracks 1 and 2 are versions of one song."""
    rng = np.random.default_rng(7)
    track_id = 0
    for cluster in range(N_CLUSTERS):
        for i in range(PER_CLUSTER):
            track_id += 1
            file_hash = f"h{track_id}"
            group = "alpha" if track_id in (1, 2) else f"song {track_id}"
            conn.execute(
                "INSERT INTO tracks (track_id, file_path, file_hash, title, soundtrack,"
                " duration_seconds, title_group) VALUES (?, ?, ?, ?, 'OST', 120, ?)",
                (track_id, f"{track_id}.flac", file_hash, f"Track {track_id}", group),
            )
            conn.execute(
                "INSERT INTO audio_features (track_id, mfcc_vector, bpm, musical_key, mode,"
                " loudness, spectral_centroid, onset_density, harmonic_percussive_ratio)"
                " VALUES (?, x'00', ?, ?, 'major', ?, ?, ?, ?)",
                (track_id, 90 + 30 * cluster + i, KEYS[i % 4], -10 - cluster,
                 1500 + 400 * cluster, 2 + cluster, 1.5),
            )
            conn.execute(
                "INSERT INTO clusters (track_id, cluster_id, cluster_name, umap_x, umap_y)"
                " VALUES (?, ?, ?, ?, ?)",
                (track_id, cluster, f"Cluster {cluster}", float(cluster), float(i)),
            )
            moods = [["calm", "dreamy"], ["tense", "epic"], ["playful", "happy"]][cluster]
            conn.execute(
                "INSERT INTO enrichment (track_id, model, prompt_version, moods, energy, style,"
                " instrumentation) VALUES (?, 'qwen2.5:7b', 'evidence-v1', ?, ?, ?, ?)",
                (track_id, json.dumps(moods), ["low", "high", "medium"][cluster],
                 ["ambient", "metal", "chiptune"][cluster], json.dumps(["synthesizer"])),
            )
            for model in (CLAP_MODEL_ID, MERT_MODEL_ID):
                path = embedding_path(cache, model, file_hash)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, _vector(rng, cluster))
    # A track with no cluster is left out of the library.
    conn.execute("INSERT INTO tracks (track_id, file_path, file_hash, title) "
                 "VALUES (99, '99.flac', 'h99', 'Loose')")
    conn.execute("INSERT INTO audio_features (track_id, mfcc_vector, bpm) VALUES (99, x'00', 100)")
    conn.commit()


@pytest.fixture
def lib_setup(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    cache = tmp_path / "cache"
    build_library(conn, cache)
    library = load_library(conn, cache)
    yield conn, library, HybridIndex(library)
    conn.close()


def cluster_of(library, track_id):
    return library.track(track_id).cluster_id


# ---- library ---------------------------------------------------------------


def test_library_loads_clustered_tracks_with_tags(lib_setup):
    _, library, _ = lib_setup
    assert len(library) == N_CLUSTERS * PER_CLUSTER
    assert 99 not in library
    track = library.track(1)
    assert track.moods == ["calm", "dreamy"]
    assert {"mood:calm", "style:ambient", "energy:low"} <= track.tags()
    assert np.allclose(np.linalg.norm(library.clap, axis=1), 1, atol=1e-5)


# ---- components ------------------------------------------------------------


def test_percentile_puts_closest_track_at_one():
    sims = np.array([1.0, 0.9, 0.1, 0.5])
    out = _percentile(sims, 0)
    assert out[0] == 1.0 and out[1] == 1.0 and out[2] == 0.0
    assert 0 < out[3] < 1


def test_tempo_counts_half_and_double_time_as_close():
    bpm = np.array([120.0, 60.0, 240.0, 150.0, np.nan])
    out = _tempo_score(bpm, 120.0)
    assert out[0] == 1.0 and out[1] == pytest.approx(1.0) and out[2] == pytest.approx(1.0)
    assert out[3] < 0.3
    assert out[4] == 0.5


def test_key_scores_relative_and_fifth():
    pitch = np.array([0, 9, 7, 1, 0])          # C, A, G, C#, C
    minor = np.array([False, True, False, False, True])
    out = _key_score(pitch, minor, 0, False)   # seed: C major
    assert list(out) == [1.0, 0.8, 0.6, 0.0, 0.5]


def test_components_are_between_zero_and_one(lib_setup):
    _, _, index = lib_setup
    comps = index.components(0)
    assert set(comps) == set(COMPONENTS)
    for values in comps.values():
        assert values.min() >= 0 and values.max() <= 1


# ---- ranking ---------------------------------------------------------------


def test_recommend_leaves_out_the_seed_and_its_versions(lib_setup):
    _, library, index = lib_setup
    rec = index.recommend(1, count=10)
    ids = [p.track_id for p in rec.picks]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert 1 not in ids and 2 not in ids        # 2 is another version of 1
    groups = [library.track(t).title_group for t in ids]
    assert len(groups) == len(set(groups))


def test_recommend_prefers_the_seeds_cluster(lib_setup):
    _, library, index = lib_setup
    rec = index.recommend(10, count=5, mmr_lambda=1.0)
    assert all(cluster_of(library, p.track_id) == 1 for p in rec.picks)


def test_pure_score_order_without_mmr(lib_setup):
    _, _, index = lib_setup
    rec = index.recommend(3, count=8, mmr_lambda=1.0)
    scores = [p.score for p in rec.picks]
    assert scores == sorted(scores, reverse=True)


def test_every_pick_has_reasons_and_components(lib_setup):
    _, _, index = lib_setup
    rec = index.recommend(5)
    assert rec.weights == PRIOR_WEIGHTS and rec.ratings_used == 0
    assert rec.latency_ms < 1000
    for pick in rec.picks:
        assert 1 <= len(pick.reasons) <= 3
        assert all(r["label"] and r["detail"] for r in pick.reasons)
        assert set(pick.components) == set(COMPONENTS)
        assert 0 <= pick.match <= 1


# ---- preference model ------------------------------------------------------


def _ratings_liking_cluster(library, index, liked, n):
    """Ratings from a listener who gives 5 stars to one cluster and 1 to the rest."""
    out, seeds = [], [t.track_id for t in library.tracks]
    i = 0
    while len(out) < n:
        seed = seeds[i % len(seeds)]
        for pick in index.recommend(seed, count=10, mmr_lambda=0.0).picks:
            stars = 5 if cluster_of(library, pick.track_id) == liked else 1
            out.append(Rating(pick.track_id, seed, stars))
            if len(out) == n:
                break
        i += 1
    return out


def test_ratings_for_refit_uses_whole_blocks():
    ratings = [Rating(1, 2, 3)] * (REFIT_EVERY * 2 + 7)
    assert len(ratings_for_refit(ratings)) == REFIT_EVERY * 2
    assert ratings_for_refit(ratings[: REFIT_EVERY - 1]) == []


def test_no_model_before_the_first_block(lib_setup):
    _, library, index = lib_setup
    ratings = _ratings_liking_cluster(library, index, 2, REFIT_EVERY - 1)
    assert fit_preferences(index, ratings) is None


def test_model_learns_the_liked_cluster(lib_setup):
    _, library, index = lib_setup
    model = fit_preferences(index, _ratings_liking_cluster(library, index, 2, 60))
    assert model.ratings_used == 60
    assert sum(model.weights.values()) == pytest.approx(1.0)
    taste = {c: model.taste[index.clusters == c].mean() for c in range(N_CLUSTERS)}
    assert taste[2] > taste[0] and taste[2] > taste[1]
    liked = next(t.track_id for t in library.tracks if t.cluster_id == 2)
    other = next(t.track_id for t in library.tracks if t.cluster_id == 0)
    predicted = model.predict_stars(index, liked, [liked, other])
    assert predicted[0] > predicted[1]
    assert all(1 <= p <= 5 for p in predicted)


def test_model_changes_only_at_block_boundaries(lib_setup):
    _, library, index = lib_setup
    ratings = _ratings_liking_cluster(library, index, 2, 25)
    a = fit_preferences(index, ratings[:20])
    b = fit_preferences(index, ratings)
    assert a.ratings_used == b.ratings_used == 20
    assert np.allclose(a.taste, b.taste)


def test_constant_ratings_keep_the_prior_weights(lib_setup):
    _, library, index = lib_setup
    ratings = [Rating(t.track_id, 1, 4) for t in library.tracks[2:12]]
    model = fit_preferences(index, ratings)
    assert model.weights == pytest.approx(PRIOR_WEIGHTS)
    assert np.allclose(model.taste, 0)


def test_taste_reason_names_a_liked_track(lib_setup):
    _, library, index = lib_setup
    model = fit_preferences(index, _ratings_liking_cluster(library, index, 2, 60))
    seed = next(t.track_id for t in library.tracks if t.cluster_id == 2)
    rec = index.recommend(seed, preferences=model)
    reasons = [r for p in rec.picks for r in p.reasons if r["kind"] == "taste"]
    assert reasons and "which you rated 5 stars" in reasons[0]["detail"]


# ---- logging ---------------------------------------------------------------


def test_requests_and_ratings_are_logged(lib_setup, tmp_path):
    conn, _, index = lib_setup
    rec = index.recommend(1, count=5)
    request_id = log_request(conn, rec)
    row = conn.execute("SELECT * FROM rec_log WHERE request_id = ?", (request_id,)).fetchone()
    assert json.loads(row["ranked_track_ids"]) == [p.track_id for p in rec.picks]
    details = json.loads(row["component_scores"])
    assert set(details["picks"][0]["components"]) == set(COMPONENTS)
    assert details["ratings_used"] == 0

    first = rec.picks[0].track_id
    _, is_new = record_rating(conn, first, 4, request_id, 1)
    _, again = record_rating(conn, first, 2, request_id, 1)   # a correction
    record_rating(conn, rec.picks[1].track_id, 5, request_id, 1)
    assert is_new and not again
    assert request_ratings(conn, request_id) == {first: 2, rec.picks[1].track_id: 5}
    assert [r.stars for r in load_ratings(conn)] == [2, 5]

    counts = export_logs(conn, tmp_path / "out")
    assert counts == {"rec_log.csv": 1, "ratings.csv": 2, "listens.csv": 0}
    with (tmp_path / "out" / "ratings.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["title"] == f"Track {first}" and rows[0]["seed_title"] == "Track 1"


def test_rating_must_be_one_to_five(lib_setup):
    conn, _, _ = lib_setup
    with pytest.raises(ValueError):
        record_rating(conn, 1, 6)


# ---- CLI -------------------------------------------------------------------


def test_cli_hybrid_recommend_logs_the_request(tmp_path, capsys):
    data = tmp_path / "state"
    conn = connect(data / "localpicks.db")
    init_db(conn)
    build_library(conn, data / "cache")
    conn.close()
    config = tmp_path / "config.toml"
    config.write_text('[paths]\ndata_dir = "state"\ncache_dir = "state/cache"\n'
                      'exports_dir = "out"\n')
    assert main(["--config", str(config), "build-index"]) == 0

    assert main(["--config", str(config), "recommend", "--track-id", "1", "--count", "3"]) == 0
    out = capsys.readouterr().out
    assert "logged as request 1" in out and "  3. " in out

    assert main(["--config", str(config), "export-logs"]) == 0
    assert (tmp_path / "out" / "rec_log.csv").exists()
