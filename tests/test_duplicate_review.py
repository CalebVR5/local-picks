import csv

import numpy as np

from localpicks import cluster_report, duplicate_review
from localpicks.db import connect, init_db


def vectors():
    v = np.eye(5)
    v[1] = v[0]  # tracks 1 and 2: identical audio
    v[3] = v[2] + 0.12 * np.eye(5)[4]  # tracks 3 and 4: near duplicates
    return v


def test_flags_put_pairs_first_then_short_tracks():
    durations = {1: 200.0, 2: 200.0, 3: 150.0, 4: 151.0, 5: 70.0}
    models = {"MERT": ([1, 2, 3, 4, 5], vectors())}

    flags = duplicate_review.find_flags(durations, models)

    assert [(f.kind, f.track_ids) for f in flags] == [
        ("identical audio", (1, 2)),
        ("near duplicate", (3, 4)),
        ("short fragment", (5,)),
    ]


def test_a_pair_found_by_both_models_is_flagged_once():
    durations = {t: 200.0 for t in range(1, 6)}
    models = {"MERT": ([1, 2, 3, 4, 5], vectors()), "CLAP": ([5, 4, 3, 2, 1], vectors()[::-1])}

    flags = duplicate_review.find_flags(durations, models)

    assert [f.track_ids for f in flags] == [(1, 2), (3, 4)]


def write(path, *rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(duplicate_review.COLUMNS)
        for flag_id, tid, decision in rows:
            writer.writerow([flag_id, "near duplicate", tid, "t", "s", "100", "f", "", "", decision, ""])
    return path


def test_review_counts_decisions_and_reports_problems(tmp_path):
    path = write(tmp_path / "r.csv", (1, 10, "remove"), (1, 11, "Keep"), (2, 12, ""),
                 (3, 13, "delete"), (4, 14, "remove"), (4, 15, "remove"))  # fmt: skip

    review = duplicate_review.read_sheet(path)

    assert (review.rows, review.undecided) == (6, 1)
    assert review.counts() == {"remove": 3, "keep": 1}
    assert review.problems == ["row 5 (track 13): decision 'delete' should be keep or remove"]
    assert "flag 4: both tracks" in review.warnings[0]


def test_write_sheet_never_overwrites(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    for t in (1, 2):
        conn.execute("INSERT INTO tracks (track_id, file_path, file_hash, title, duration_seconds)"
                     " VALUES (?, ?, ?, 'Song', 100)", (t, f"{t}.mp3", f"h{t}"))  # fmt: skip
    flag = duplicate_review.Flag("identical audio", (1, 2), 1.0)
    path = tmp_path / "review.csv"

    assert duplicate_review.write_sheet(conn, [flag], path)
    rows = list(csv.DictReader(path.open()))
    assert [r["paired_with"] for r in rows] == ["2 Song", "1 Song"]
    assert not duplicate_review.write_sheet(conn, [flag], path)


def test_listening_score_needs_every_track_marked_yes(tmp_path):
    path = tmp_path / "listen.csv"
    path.write_text(
        "cluster_id,track_id,title,file_path,listener_name,nameable\n"
        "0,1,a,a,calm piano,yes\n0,2,b,b,calm piano,yes\n"
        "1,3,c,c,battle,yes\n1,4,d,d,,no\n2,5,e,e,,\n",
        encoding="utf-8",
    )

    results = cluster_report.score_listening_sheet(path)

    assert [(r.cluster_id, r.listener_name, r.nameable) for r in results] == [
        (0, "calm piano", True), (1, "battle", False)]  # fmt: skip


def test_apply_deletes_removed_tracks_and_their_rows(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    for t in (1, 2):
        conn.execute("INSERT INTO tracks (track_id, file_path, file_hash, title, duration_seconds)"
                     " VALUES (?, ?, ?, 'Song', 100)", (t, f"{t}.mp3", f"h{t}"))  # fmt: skip
        conn.execute("INSERT INTO evidence (track_id, type, value) VALUES (?, 'file_tag', 'x')", (t,))
    conn.commit()
    path = write(tmp_path / "r.csv", (1, 1, "remove"), (1, 2, "keep"))
    with path.open() as handle:  # point the sheet's file_path column at the real paths
        text = handle.read().replace(",f,", ",1.mp3,", 1).replace(",f,", ",2.mp3,", 1)
    path.write_text(text)

    removed = duplicate_review.apply(conn, duplicate_review.removed_paths(path))

    assert [r["track_id"] for r in removed] == [1]
    assert [r[0] for r in conn.execute("SELECT track_id FROM tracks")] == [2]
    assert [r[0] for r in conn.execute("SELECT track_id FROM evidence")] == [2]


def test_removed_paths_is_empty_without_a_sheet(tmp_path):
    assert duplicate_review.removed_paths(tmp_path / "missing.csv") == frozenset()
