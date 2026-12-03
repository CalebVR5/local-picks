import sqlite3

import pytest

from localpicks.db import SCHEMA_VERSION, SchemaVersionError, connect, init_db


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "nested" / "test.db")
    init_db(connection)
    yield connection
    connection.close()


def add_track(conn, path="/music/a.flac"):
    return conn.execute(
        "INSERT INTO tracks (file_path, file_hash) VALUES (?, 'abc')", (path,)
    ).lastrowid


def test_creates_every_table_and_sets_version(conn):
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert tables == {
        "tracks",
        "audio_features",
        "clusters",
        "enrichment",
        "evidence",
        "ratings",
        "rec_log",
        "listens",
    }
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_init_is_repeatable_and_keeps_data(conn):
    add_track(conn)
    conn.commit()

    init_db(conn)

    assert conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] == 1


def test_other_schema_version_is_refused(conn):
    conn.execute("PRAGMA user_version = 99")

    with pytest.raises(SchemaVersionError):
        init_db(conn)


@pytest.mark.parametrize("stars", [0, 6])
def test_stars_must_be_one_to_five(conn, stars):
    track = add_track(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO ratings (track_id, stars) VALUES (?, ?)", (track, stars)
        )


def test_file_paths_are_unique(conn):
    add_track(conn)

    with pytest.raises(sqlite3.IntegrityError):
        add_track(conn)


def test_deleting_a_track_cascades_but_keeps_logs(conn):
    track = add_track(conn)
    conn.execute("INSERT INTO audio_features (track_id, bpm) VALUES (?, 120)", (track,))
    request = conn.execute(
        "INSERT INTO rec_log (seed_track_id, ranked_track_ids, component_scores)"
        " VALUES (?, '[]', '{}')",
        (track,),
    ).lastrowid

    conn.execute("DELETE FROM tracks WHERE track_id = ?", (track,))

    assert conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0] == 0
    row = conn.execute(
        "SELECT seed_track_id FROM rec_log WHERE request_id = ?", (request,)
    ).fetchone()
    assert row["seed_track_id"] is None
