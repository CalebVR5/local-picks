import csv
import shutil
import subprocess

import pytest

from localpicks import scanner
from localpicks.db import connect, init_db
from localpicks.scanner import (
    REASON_REVIEWED,
    REASON_TOO_SHORT,
    REASON_UNREADABLE,
    ScanError,
    scan_library,
    source_label,
    write_removal_log,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_track(path, seconds=61, title="Song", album="Album", date="2019"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-t", str(seconds),
            "-i", "anullsrc=r=8000:cl=mono",
            "-metadata", f"title={title}",
            "-metadata", f"album={album}",
            "-metadata", f"date={date}",
            "-metadata", "composer=Someone",
            str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "db" / "test.db")
    init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    return root


def tracks(conn):
    return conn.execute("SELECT * FROM tracks ORDER BY file_path").fetchall()


def test_reads_tags_and_stores_relative_paths(conn, library):
    make_track(library / "Vol. 32 - Persona" / "a.flac", title="Last Surprise")

    report = scan_library(conn, library)

    row = tracks(conn)[0]
    assert report.added == 1
    assert row["file_path"] == "Vol. 32 - Persona/a.flac"
    assert row["title"] == "Last Surprise"
    assert row["composer"] == "Someone"
    assert row["soundtrack"] == "Album"
    assert row["source_label"] == "Persona"
    assert row["year"] == 2019
    assert row["duration_seconds"] == pytest.approx(61, abs=0.1)
    assert len(row["file_hash"]) == 64


def test_skips_sidecars_and_non_audio(conn, library):
    make_track(library / "a.flac")
    (library / "._a.flac").write_bytes(b"\x00" * 4096)
    (library / "cover.jpg").write_bytes(b"jpeg")
    (library / "album.zip").write_bytes(b"zip")

    report = scan_library(conn, library)

    assert report.files_found == 1
    assert report.removals == []


def test_short_tracks_are_logged_and_sixty_seconds_is_kept(conn, library):
    make_track(library / "short.flac", seconds=59, title="Fanfare")
    make_track(library / "exact.flac", seconds=60)

    report = scan_library(conn, library)

    assert [row["file_path"] for row in tracks(conn)] == ["exact.flac"]
    assert [(r.file_path, r.reason) for r in report.removals] == [
        ("short.flac", REASON_TOO_SHORT)
    ]
    assert report.removals[0].title == "Fanfare"


def test_corrupt_file_is_logged_without_stopping(conn, library):
    (library / "bad.mp3").write_bytes(b"this is not audio")
    make_track(library / "good.flac")

    report = scan_library(conn, library)

    assert report.added == 1
    assert report.removals[0].reason == REASON_UNREADABLE


def test_rescan_leaves_unchanged_tracks_alone(conn, library):
    make_track(library / "a.flac")
    scan_library(conn, library)
    track_id = tracks(conn)[0]["track_id"]
    conn.execute("INSERT INTO audio_features (track_id, bpm) VALUES (?, 1)", (track_id,))
    conn.commit()

    report = scan_library(conn, library)

    assert (report.unchanged, report.added, report.changed) == (1, 0, 0)
    assert conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0] == 1


def test_changed_file_keeps_id_and_clears_derived_data(conn, library):
    path = make_track(library / "a.flac", title="Old")
    scan_library(conn, library)
    track_id = tracks(conn)[0]["track_id"]
    conn.execute("INSERT INTO audio_features (track_id, bpm) VALUES (?, 1)", (track_id,))
    conn.commit()
    make_track(path, title="New")

    report = scan_library(conn, library)

    row = tracks(conn)[0]
    assert report.changed == 1
    assert (row["track_id"], row["title"]) == (track_id, "New")
    assert conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0] == 0


def test_moved_file_keeps_its_id_and_features(conn, library):
    path = make_track(library / "a.flac")
    scan_library(conn, library)
    track_id = tracks(conn)[0]["track_id"]
    conn.execute("INSERT INTO audio_features (track_id, bpm) VALUES (?, 1)", (track_id,))
    conn.commit()
    (library / "new").mkdir()
    path.rename(library / "new" / "a.flac")

    report = scan_library(conn, library)

    row = tracks(conn)[0]
    assert (report.moved, report.deleted, report.added) == (1, 0, 0)
    assert (row["track_id"], row["file_path"]) == (track_id, "new/a.flac")
    assert conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0] == 1


def test_copied_file_becomes_a_second_track(conn, library):
    path = make_track(library / "a.flac")
    scan_library(conn, library)
    shutil.copy(path, library / "b.flac")

    report = scan_library(conn, library)

    assert (report.added, report.moved, report.unchanged) == (1, 0, 1)


def test_deleted_file_is_removed(conn, library):
    make_track(library / "a.flac", title="Keep")
    gone = make_track(library / "b.flac", title="Gone")
    scan_library(conn, library)
    gone.unlink()

    report = scan_library(conn, library)

    assert report.deleted == 1
    assert [row["title"] for row in tracks(conn)] == ["Keep"]


def test_file_shortened_below_cutoff_leaves_the_library(conn, library):
    path = make_track(library / "a.flac")
    scan_library(conn, library)
    make_track(path, seconds=10)

    report = scan_library(conn, library)

    assert report.deleted == 1
    assert report.count_removed(REASON_TOO_SHORT) == 1


def test_read_error_does_not_delete_an_indexed_track(conn, library, monkeypatch):
    make_track(library / "a.flac")
    scan_library(conn, library)

    def fail(path):
        raise OSError("drive hiccup")

    monkeypatch.setattr("localpicks.scanner.hash_file", fail)
    report = scan_library(conn, library)

    assert report.deleted == 0
    assert len(tracks(conn)) == 1
    assert report.removals[0].reason == REASON_UNREADABLE


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_absent_or_empty_library_changes_nothing(conn, library, tmp_path, state):
    make_track(library / "a.flac")
    scan_library(conn, library)
    target = tmp_path / "unmounted"
    if state == "empty":
        target.mkdir()

    with pytest.raises(ScanError):
        scan_library(conn, target)

    assert len(tracks(conn)) == 1


def test_failed_write_rolls_back_the_whole_scan(conn, library, monkeypatch):
    make_track(library / "a.flac", title="A")
    make_track(library / "b.flac", title="B")
    real_insert = scanner._insert_track
    calls = []

    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        real_insert(*args)

    monkeypatch.setattr("localpicks.scanner._insert_track", fail_second)
    with pytest.raises(RuntimeError):
        scan_library(conn, library)

    assert tracks(conn) == []


def test_removal_log_round_trips(conn, library, tmp_path):
    make_track(library / "short, one.flac", seconds=5, title="Short")
    make_track(library / "keep.flac")
    report = scan_library(conn, library)
    log = tmp_path / "exports" / "removed.csv"

    write_removal_log(report.removals, log)

    with log.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["file_path"] == "short, one.flac"
    assert rows[0]["reason"] == REASON_TOO_SHORT
    assert float(rows[0]["duration_seconds"]) == pytest.approx(5, abs=0.1)


@pytest.mark.parametrize(
    ("path", "title", "album", "expected"),
    [
        ("Vol. 12 - EarthBound (Mother)/x.mp3", "Song (for 3DS)", "S", "EarthBound (Mother)"),
        ("Disc 1/x.flac", "Ground BGM (Ska) (Super Mario World)", "Mario Kart World: U", "Super Mario World"),
        ("Disc 1/x.flac", "Boo Cinema (Inside the Screen) (Final Lap)", "Mario Kart World: U", None),
        ("Disc 1/x.flac", "Crown City", "Mario Kart World: U", None),
        ("other/x.flac", "Song (Live)", "Some Album", None),
    ],
)  # fmt: skip
def test_source_label(path, title, album, expected):
    assert source_label(path, title, album) == expected


def test_files_removed_in_review_stay_out(conn, library):
    make_track(library / "a.flac")
    make_track(library / "b.flac")
    scan_library(conn, library)

    report = scan_library(conn, library, excluded=frozenset({"b.flac"}))

    assert [r["file_path"] for r in tracks(conn)] == ["a.flac"]
    assert report.deleted == 1
    assert [(r.file_path, r.reason) for r in report.removals] == [("b.flac", REASON_REVIEWED)]
