import csv
import shutil
import subprocess

import numpy as np
import pytest

from localpicks.clips import ClipUnavailable, clip_path, clip_window, ensure_clip
from localpicks.db import SCHEMA_VERSION, connect, init_db
from localpicks.feedback import (
    export_logs,
    load_listens,
    load_ratings,
    log_listen,
    record_rating,
    update_rating,
)
from localpicks.hybrid import HybridIndex
from localpicks.library import load_library
from localpicks.preference import Listen, Rating, fit_preferences
from test_hybrid import build_library, cluster_of


@pytest.fixture
def lib_setup(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    cache = tmp_path / "cache"
    build_library(conn, cache)
    library = load_library(conn, cache)
    yield conn, library, HybridIndex(library)
    conn.close()


# ---- schema upgrade --------------------------------------------------------


def test_version_1_database_is_upgraded_and_keeps_rows(tmp_path):
    conn = connect(tmp_path / "old.db")
    init_db(conn)
    conn.execute("INSERT INTO tracks (file_path, file_hash) VALUES ('a.flac', 'x')")
    conn.execute("DROP TABLE listens")
    conn.execute("PRAGMA user_version = 1")
    conn.commit()

    init_db(conn)

    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] == 1
    log_listen(conn, 1, 12, 30, False, "listen")
    assert len(load_listens(conn)) == 1


# ---- clips -----------------------------------------------------------------


def test_clip_window_is_centred_and_fits_short_tracks():
    assert clip_window(200) == (85.0, 30.0)
    assert clip_window(20) == (0.0, 20.0)


def test_clip_needs_the_drive_unless_cached(tmp_path):
    with pytest.raises(ClipUnavailable, match="music drive"):
        ensure_clip(tmp_path / "not-mounted", tmp_path, "a.flac", "abc", 100)
    cached = clip_path(tmp_path, "abc")
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"ID3")
    assert ensure_clip(None, tmp_path, "a.flac", "abc", 100) == cached


def test_missing_file_on_the_drive_is_reported(tmp_path):
    (tmp_path / "lib").mkdir()
    with pytest.raises(ClipUnavailable, match="missing"):
        ensure_clip(tmp_path / "lib", tmp_path / "cache", "gone.flac", "abc", 100)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_clip_is_cut_from_the_middle(tmp_path):
    library = tmp_path / "lib"
    library.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=50",
                    str(library / "tone.wav")], check=True)
    out = ensure_clip(library, tmp_path / "cache", "tone.wav", "tonehash", 50)
    assert out == clip_path(tmp_path / "cache", "tonehash") and out.stat().st_size > 1000
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert float(probe.stdout) == pytest.approx(30, abs=0.3)
    assert not list(out.parent.glob("*.partial*"))


# ---- listens ---------------------------------------------------------------


@pytest.mark.parametrize("heard, skipped, signal", [
    (3, True, -1),     # skipped early: weak no
    (15, True, 0),     # skipped after a while: no signal
    (29.5, False, 1),  # heard to the end: weak yes
    (30, True, 1),     # skip pressed at the very end still heard it all
    (12, False, 0),
])
def test_listen_signal(heard, skipped, signal):
    assert Listen(1, None, heard, 30, skipped).signal == signal


def test_listens_are_logged_clamped_and_exported(lib_setup, tmp_path):
    conn, _, _ = lib_setup
    log_listen(conn, 3, 45, 30, False, "listen", None, 1)   # more than the clip: clamped
    log_listen(conn, 4, 2.5, 30, True, "recommend")
    items = load_listens(conn)
    assert [(i.track_id, i.seconds_heard, i.skipped) for i in items] == [(3, 30, False), (4, 2.5, True)]
    assert items[0].seed_track_id == 1 and items[0].listened_at

    counts = export_logs(conn, tmp_path / "out")
    assert counts["listens.csv"] == 2
    with (tmp_path / "out" / "listens.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[1]["source"] == "recommend" and rows[1]["title"] == "Track 4"


def test_update_rating_corrects_in_place(lib_setup):
    conn, _, _ = lib_setup
    rating_id, _ = record_rating(conn, 5, 2)
    update_rating(conn, rating_id, 5)
    assert [r.stars for r in load_ratings(conn)] == [5]
    with pytest.raises(ValueError):
        update_rating(conn, rating_id, 0)


# ---- listens in the preference model --------------------------------------


def _ratings(library, liked, n, seed=1):
    """n ratings from one seed: 5 stars for the liked cluster, 1 for the rest."""
    return [Rating(t.track_id, seed, 5 if t.cluster_id == liked else 1, rated_at="2026-12-01T10:00")
            for t in library.tracks[:n]]


def test_listens_alone_make_no_model(lib_setup):
    _, library, index = lib_setup
    heard = [Listen(t.track_id, 1, 30, 30, False) for t in library.tracks]
    assert fit_preferences(index, [], heard) is None


def test_listens_are_weighted_in_and_counted(lib_setup):
    _, library, index = lib_setup
    ratings = _ratings(library, 2, 10)
    liked = [t.track_id for t in library.tracks if t.cluster_id == 2]
    heard = [Listen(t, 1, 30, 30, False, "2026-12-01T09:00") for t in liked]
    base = fit_preferences(index, ratings)
    with_listens = fit_preferences(index, ratings, heard)
    assert base.listens_used == 0 and with_listens.listens_used == len(liked)
    assert with_listens.ratings_used == 10
    gap = lambda m: m.taste[index.clusters == 2].mean() - m.taste[index.clusters == 0].mean()
    assert gap(with_listens) > gap(base)


def test_listens_after_the_block_and_rated_pairs_are_left_out(lib_setup):
    _, library, index = lib_setup
    ratings = _ratings(library, 2, 10)
    late = Listen(library.tracks[20].track_id, 1, 30, 30, False, "2026-12-02T00:00")
    rated_pair = Listen(ratings[0].track_id, 1, 2, 30, True, "2026-12-01T09:00")
    neutral = Listen(library.tracks[21].track_id, 1, 15, 30, True, "2026-12-01T09:00")
    model = fit_preferences(index, ratings, [late, rated_pair, neutral])
    assert model.listens_used == 0


def test_ratings_without_a_seed_still_teach_taste(lib_setup):
    _, library, index = lib_setup
    ratings = [Rating(t.track_id, None, 5 if t.cluster_id == 1 else 1) for t in library.tracks[:20]]
    model = fit_preferences(index, ratings)
    assert model.ratings_used == 20
    taste = {c: model.taste[index.clusters == c].mean() for c in range(3)}
    assert taste[1] > taste[0] and taste[1] > taste[2]
    assert np.isfinite(model.predict_stars(index, 1, [2, 3])).all()


# ---- radio -----------------------------------------------------------------


def test_recommend_can_exclude_tracks_already_queued(lib_setup):
    _, library, index = lib_setup
    first = [p.track_id for p in index.recommend(10, count=5).picks]
    again = [p.track_id for p in index.recommend(10, count=5, exclude=set(first)).picks]
    assert not set(first) & set(again)
    assert all(cluster_of(library, t) in range(3) for t in again)
