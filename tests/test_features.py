import shutil
import subprocess

import numpy as np
import pytest

from localpicks.audio import (
    SAMPLE_RATE,
    AudioDecodeError,
    decode_window,
    window_starts,
)
from localpicks.db import connect, init_db
from localpicks.features import estimate_key, extract_features, is_silent
from localpicks.indexing import (
    average_embedding,
    embedding_path,
    index_tracks,
    load_tracks_with_status,
)
from localpicks.scanner import ScanError, scan_library
from localpicks.subset import select_subset, title_key

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_tone(path, seconds=70, source="sine=frequency=440:r=48000"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-t", str(seconds),
         "-i", source, "-metadata", f"title={path.stem}", str(path)],
        check=True,
    )  # fmt: skip
    return path


class FakeEmbedder:
    model_id = "fake/model"

    def __init__(self):
        self.calls = 0

    def embed(self, windows, sample_rate):
        self.calls += 1
        return np.ones((len(windows), 4), dtype=np.float32)


def test_windows_are_centred_at_quarters():
    assert window_starts(100.0) == [20.0, 45.0, 70.0]


def test_windows_stay_inside_short_tracks():
    assert window_starts(6.0) == [0.0, 0.0, 0.0]


@needs_ffmpeg
def test_decode_returns_exact_mono_window(tmp_path):
    path = make_tone(tmp_path / "a.flac", seconds=30)

    samples = decode_window(path, 5.0)

    assert samples.dtype == np.float32
    assert len(samples) == 10 * SAMPLE_RATE
    assert np.abs(samples).max() > 0.01


@needs_ffmpeg
def test_decode_rejects_corrupt_file(tmp_path):
    path = tmp_path / "bad.mp3"
    path.write_bytes(b"not audio")

    with pytest.raises(AudioDecodeError):
        decode_window(path, 0.0)


def test_average_embedding_is_unit_length():
    vectors = np.array([[3.0, 0.0], [0.0, 4.0]])

    result = average_embedding(vectors)

    assert np.linalg.norm(result) == pytest.approx(1.0)
    assert result[0] == pytest.approx(result[1])


def clicks(bpm, seconds=10, sample_rate=SAMPLE_RATE):
    signal = np.zeros(seconds * sample_rate, dtype=np.float32)
    step = int(60 / bpm * sample_rate)
    for start in range(0, len(signal) - 200, step):
        signal[start : start + 200] = 0.8
    return signal


def test_features_measure_tempo_and_shape():
    windows = [clicks(120), clicks(120), clicks(120)]

    features = extract_features(windows, SAMPLE_RATE)

    assert features.bpm == pytest.approx(120, abs=6)
    assert features.onset_density == pytest.approx(2.0, abs=0.5)
    assert features.mfcc_vector.shape == (40,)
    assert np.isfinite(features.mfcc_vector).all()


@pytest.mark.parametrize(
    ("notes", "expected"),
    [
        ({0: 1.0, 4: 0.8, 7: 0.9, 5: 0.4, 9: 0.4, 11: 0.3, 2: 0.4}, ("C", "major")),
        ({9: 1.0, 0: 0.8, 4: 0.9, 2: 0.4, 5: 0.3, 11: 0.3, 7: 0.3}, ("A", "minor")),
    ],
)
def test_key_estimation(notes, expected):
    chroma = np.zeros(12)
    for pitch, weight in notes.items():
        chroma[pitch] = weight

    assert estimate_key(chroma) == expected


def test_silence_detection():
    assert is_silent(np.zeros(1000, dtype=np.float32))
    assert not is_silent(np.full(1000, 0.1, dtype=np.float32))


def test_title_key_ignores_versions_and_punctuation():
    assert title_key("Rainbow Road (Lap 2 Intro)") == "rainbow road"
    assert title_key("Jump Up, Super Star!") == "jump up super star"


def subset_tracks():
    tracks = [
        {"track_id": i, "title": f"Solo {i}", "soundtrack": "A" if i % 4 else "B"}
        for i in range(400)
    ]
    for group in range(30):
        for version in range(3):
            track_id = 400 + group * 3 + version
            soundtrack = "A" if version else "B"
            tracks.append(
                {"track_id": track_id, "title": f"Theme {group}", "soundtrack": soundtrack}
            )
    return tracks


def test_subset_is_reproducible_with_requested_size():
    first = select_subset(subset_tracks(), 100)
    second = select_subset(subset_tracks(), 100)

    assert len({track["track_id"] for track in first}) == 100
    assert first == second


def test_subset_contains_repeated_titles_and_both_soundtracks():
    chosen = select_subset(subset_tracks(), 100)

    repeated = [track for track in chosen if track["title"].startswith("Theme")]
    assert len(repeated) >= 40
    assert {track["soundtrack"] for track in chosen} == {"A", "B"}


def test_subset_larger_than_library_returns_everything():
    tracks = subset_tracks()

    assert len(select_subset(tracks, 10_000)) == len(tracks)


@pytest.fixture
def scanned(tmp_path):
    library = tmp_path / "library"
    make_tone(library / "a.flac")
    make_tone(library / "b.flac", source="sine=frequency=660:r=48000")
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    scan_library(conn, library)
    yield conn, library, tmp_path / "cache"
    conn.close()


@needs_ffmpeg
def test_index_stores_features_and_cached_embedding(scanned):
    conn, library, cache = scanned
    tracks = load_tracks_with_status(conn)

    report = index_tracks(conn, library, tracks, FakeEmbedder(), cache)

    assert report.processed == 2
    row = conn.execute("SELECT * FROM audio_features LIMIT 1").fetchone()
    assert len(row["mfcc_vector"]) == 40 * 4
    assert row["mode"] in {"major", "minor"}
    saved = np.load(embedding_path(cache, "fake/model", tracks[0]["file_hash"]))
    assert np.linalg.norm(saved) == pytest.approx(1.0)


@needs_ffmpeg
def test_second_run_skips_finished_tracks(scanned):
    conn, library, cache = scanned
    index_tracks(conn, library, load_tracks_with_status(conn), FakeEmbedder(), cache)
    embedder = FakeEmbedder()

    report = index_tracks(conn, library, load_tracks_with_status(conn), embedder, cache)

    assert (report.skipped, report.processed, embedder.calls) == (2, 0, 0)


@needs_ffmpeg
def test_missing_embedding_is_recomputed_alone(scanned):
    conn, library, cache = scanned
    index_tracks(conn, library, load_tracks_with_status(conn), FakeEmbedder(), cache)
    tracks = load_tracks_with_status(conn)
    embedding_path(cache, "fake/model", tracks[0]["file_hash"]).unlink()
    embedder = FakeEmbedder()

    report = index_tracks(conn, library, tracks, embedder, cache)

    assert (report.processed, report.skipped, embedder.calls) == (1, 1, 1)


@needs_ffmpeg
def test_bad_track_is_reported_and_others_continue(scanned):
    conn, library, cache = scanned
    tracks = load_tracks_with_status(conn)
    (library / tracks[0]["file_path"]).write_bytes(b"corrupted")

    report = index_tracks(conn, library, tracks, FakeEmbedder(), cache)

    assert report.processed == 1
    assert len(report.failures) == 1


@needs_ffmpeg
def test_silent_track_is_reported(tmp_path):
    library = tmp_path / "library"
    make_tone(library / "quiet.flac", source="anullsrc=r=48000:cl=mono")
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    scan_library(conn, library)

    report = index_tracks(
        conn, library, load_tracks_with_status(conn), FakeEmbedder(), tmp_path / "c"
    )

    assert report.failures[0][1] == "all windows silent"
    conn.close()


def test_missing_library_stops_before_work(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)

    with pytest.raises(ScanError):
        index_tracks(conn, tmp_path / "gone", [], FakeEmbedder(), tmp_path / "c")
    conn.close()
