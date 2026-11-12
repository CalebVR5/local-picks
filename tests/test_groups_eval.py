import csv

import numpy as np
import pytest

from localpicks.db import connect, init_db
from localpicks.evaluate import (
    QueryResult,
    Representation,
    load_groups,
    load_mfcc,
    paired_difference,
    random_recall,
    same_song_queries,
    summarize,
)
from localpicks.groups import (
    GroupFileError,
    apply_groups,
    count_groups,
    suggest_group,
    write_review_file,
)

MKW = "Mario Kart World: Unofficial Soundtrack"
SMASH = "Super Smash Bros. Anthology"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("Rainbow Road (Medley)", MKW, None), ("Rainbow Road (Final Lap)", MKW, None)),
        (
            ("Ground BGM (Latin) (Super Mario Bros.)", MKW, "Super Mario Bros."),
            ("Ground BGM (Acoustic) (Super Mario Bros.)", MKW, "Super Mario Bros."),
        ),
        (("Vega Stage Type B", SMASH, "Street Fighter"), ("Vega Stage Type B (Pinch)", SMASH, "Street Fighter")),
        (("Big Blue (Melee)", SMASH, "F-Zero"), ("Big Blue", SMASH, "F-Zero")),
    ],
)  # fmt: skip
def test_versions_share_a_group(first, second):
    assert suggest_group(*first) == suggest_group(*second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            ("Ground BGM (Super Mario Bros. 2)", MKW, "Super Mario Bros. 2"),
            ("Ground BGM (Super Mario Bros. 3)", MKW, "Super Mario Bros. 3"),
        ),
        (("Battle! (Team Galactic)", SMASH, "Pokémon"), ("Battle! (Steven)", SMASH, "Pokémon")),
        (("Title Theme", MKW, None), ("Title Theme (Big Band) (Super Mario 64)", MKW, "Super Mario 64")),
    ],
)  # fmt: skip
def test_different_songs_stay_apart(first, second):
    assert suggest_group(*first) != suggest_group(*second)


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "test.db")
    init_db(connection)
    titles = [
        ("Theme", SMASH),
        ("Theme (Brawl)", SMASH),
        ("Other", SMASH),
        ("Jump Up, Super Star!", SMASH),
        ("Jump Up, Super Star! (Super Mario Odyssey)", MKW),
    ]
    for index, (title, soundtrack) in enumerate(titles, start=1):
        connection.execute(
            "INSERT INTO tracks (track_id, file_path, file_hash, title, soundtrack)"
            " VALUES (?, ?, 'h', ?, ?)",
            (index, f"{index}.mp3", title, soundtrack),
        )
    connection.commit()
    yield connection
    connection.close()


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_review_file_prefills_only_repeated_groups(conn, tmp_path):
    path = tmp_path / "labels" / "groups.csv"

    assert write_review_file(conn, path) == 1

    rows = {row["track_id"]: row for row in read_rows(path)}
    assert rows["1"]["group"] == rows["2"]["group"] == "theme"
    assert rows["3"]["group"] == ""
    assert "same name as" in rows["4"]["note"]


def test_review_file_is_not_overwritten(conn, tmp_path):
    path = tmp_path / "groups.csv"
    write_review_file(conn, path)

    with pytest.raises(GroupFileError):
        write_review_file(conn, path)
    write_review_file(conn, path, force=True)


def test_apply_loads_reviewed_edits(conn, tmp_path):
    path = tmp_path / "groups.csv"
    write_review_file(conn, path)
    rows = read_rows(path)
    rows[3]["group"] = rows[4]["group"] = "jump up"  # a person merges a cross-soundtrack pair
    rows[1]["group"] = ""  # and removes a false member
    write_rows(path, rows)

    assert apply_groups(conn, path) == (1, 2)
    assert set(load_groups(conn)) == {4, 5}


def test_apply_rejects_unknown_tracks(conn, tmp_path):
    path = tmp_path / "groups.csv"
    write_rows(path, [{"track_id": "99", "group": "x"}])

    with pytest.raises(GroupFileError, match="99"):
        apply_groups(conn, path)
    assert count_groups(conn) == (0, 0)


def rep(vectors):
    matrix = np.array(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return Representation("test", list(range(1, len(vectors) + 1)), matrix)


def test_recall_counts_mates_in_the_top_ten():
    # Tracks 1 and 2 point the same way; 13 unrelated tracks fill the rest.
    vectors = [[1, 0.01], [1, 0.02]] + [[np.cos(a), np.sin(a)] for a in np.linspace(2, 4, 13)]

    results = same_song_queries(rep(vectors), {1: "g", 2: "g"})

    assert [(r.track_id, r.hits, r.recall) for r in results] == [(1, 1, 1.0), (2, 1, 1.0)]


def test_mate_outside_the_top_ten_is_a_miss():
    vectors = [[1, 0], [-1, 0]] + [[1, 0.1 * i] for i in range(1, 12)]

    results = same_song_queries(rep(vectors), {1: "g", 2: "g"})

    assert all(r.hits == 0 for r in results)


def test_large_group_recall_is_capped_at_ten():
    assert QueryResult(1, "g", mates=14, hits=10).recall == 1.0
    assert QueryResult(1, "g", mates=2, hits=1).recall == 0.5


def test_random_recall_matches_the_formula():
    results = [QueryResult(1, "g", mates=1, hits=0)]

    assert random_recall(results, library_size=101) == pytest.approx(0.1)


def test_summary_and_paired_difference():
    better = [QueryResult(i, f"g{i // 2}", 1, 1) for i in range(10)]
    worse = [QueryResult(i, f"g{i // 2}", 1, 0) for i in range(10)]

    summary = summarize("x", better)
    mean, low, high = paired_difference(better, worse)

    assert (summary.recall, summary.groups, summary.hit_rate) == (1.0, 5, 1.0)
    assert (mean, low, high) == (1.0, 1.0, 1.0)


def test_mfcc_is_standardized_and_unit_length(conn):
    for track_id, values in [(1, [1.0, 100.0]), (2, [2.0, 300.0]), (3, [3.0, 200.0])]:
        conn.execute(
            "INSERT INTO audio_features (track_id, mfcc_vector) VALUES (?, ?)",
            (track_id, np.array(values, dtype=np.float32).tobytes()),
        )

    result = load_mfcc(conn)

    assert result.track_ids == [1, 2, 3]
    assert np.allclose(np.linalg.norm(result.vectors, axis=1), 1.0)
