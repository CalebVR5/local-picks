import numpy as np

from localpicks import evidence
from localpicks.db import connect, init_db


def library(tmp_path, count=12):
    """`count` tracks; tracks 1 and 2 are two versions of one song."""
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    for t in range(1, count + 1):
        conn.execute(
            "INSERT INTO tracks (track_id, file_path, file_hash, title, composer, soundtrack,"
            " source_label, year, title_group) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (t, f"{t}.mp3", f"h{t}", f"Song {t}", "Composer" if t % 2 else None, "Album",
             "Game", 2020, "pair" if t in (1, 2) else None),
        )  # fmt: skip
        conn.execute(
            "INSERT INTO audio_features (track_id, bpm, musical_key, mode, loudness,"
            " spectral_centroid, onset_density, harmonic_percussive_ratio)"
            " VALUES (?, ?, 'C', 'major', ?, ?, ?, ?)",
            (t, 100 + t, -20 + t, 1000 + 100 * t, 2 + t / 10, 1 + t / 10),
        )
        conn.execute(
            "INSERT INTO clusters (track_id, cluster_id, cluster_name) VALUES (?, ?, ?)",
            (t, 0 if t <= 6 else -1, "Calm, piano · soft" if t <= 6 else "Unclustered"),
        )
    # Every track but 12 carries the same CLAP tag.
    for t in range(1, count):
        conn.execute(
            "INSERT INTO evidence (track_id, type, value, score) VALUES (?, 'zero_shot_tag',"
            " 'mood:calm', 1.5)",
            (t,),
        )
    conn.commit()
    return conn


def vectors(count=12):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(count, 8))
    v[1] = v[0] + 0.01  # the two versions of one song sound alike
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_build_writes_each_kind_and_keeps_zero_shot_rows(tmp_path):
    conn = library(tmp_path)
    ids = list(range(1, 13))

    report = evidence.build(conn, ids, vectors())
    evidence.build(conn, ids, vectors())  # a rebuild replaces, never duplicates

    counts = dict(conn.execute("SELECT type, COUNT(*) FROM evidence GROUP BY type").fetchall())
    assert counts["zero_shot_tag"] == 11
    assert counts["audio_feature"] == 12 * 6  # key plus five measured features
    assert report.without_zero_shot == 1
    record = evidence.load_records(conn)[3]
    assert record.lines()[0] == "[e1] title: Song 3"
    assert [i.type for i in record.items] == sorted(
        (i.type for i in record.items), key=evidence.TYPE_ORDER.index
    )
    assert any('cluster: "Calm, piano · soft"' in i.text for i in record.items)
    # Noise tracks get no cluster row.
    assert not any(i.value.startswith("cluster") for i in evidence.load_records(conn)[9].items)


def test_missing_tags_are_left_out(tmp_path):
    conn = library(tmp_path)
    evidence.build(conn, list(range(1, 13)), vectors())

    texts = [i.text for i in evidence.load_records(conn)[2].items]
    assert not any(t.startswith("composer") for t in texts)


def test_neighbours_skip_other_versions_of_the_song(tmp_path):
    conn = library(tmp_path)
    tracks = {r["track_id"]: r for r in conn.execute("SELECT * FROM tracks")}

    found = evidence.nearest(list(range(1, 13)), vectors(), tracks)

    assert 2 not in found[1] and 1 not in found[1]
    assert len(found[1]) == evidence.NEIGHBOURS


def test_neighbour_tag_reports_its_share(tmp_path):
    conn = library(tmp_path)
    evidence.build(conn, list(range(1, 13)), vectors())

    # Track 12's ten neighbours all carry mood:calm (track 12 itself does not).
    item = next(i for i in evidence.load_records(conn)[12].items if i.type == "neighbour")
    assert item.text == "10 of its 10 most similar-sounding tracks have the CLAP mood tag: calm"


def test_features_carry_a_library_percentile():
    assert evidence.render("audio_feature", "tempo: 90 BPM", 0.2) == (
        "tempo: 90 BPM (slower than 80% of the library)"
    )
    assert evidence.render("zero_shot_tag", "style:boss_music", 2.04) == (
        "CLAP audio tag, style: boss music (2.0 standard deviations above the library average)"
    )


def test_fingerprint_follows_the_evidence(tmp_path):
    conn = library(tmp_path)
    evidence.build(conn, list(range(1, 13)), vectors())
    before = evidence.load_records(conn)[5].fingerprint()

    evidence.build(conn, list(range(1, 13)), vectors())
    assert evidence.load_records(conn)[5].fingerprint() == before

    conn.execute("UPDATE audio_features SET bpm = 180 WHERE track_id = 5")
    evidence.build(conn, list(range(1, 13)), vectors())
    assert evidence.load_records(conn)[5].fingerprint() != before


def test_title_only_keeps_just_the_title(tmp_path):
    conn = library(tmp_path)
    evidence.build(conn, list(range(1, 13)), vectors())

    record = evidence.title_only(evidence.load_records(conn)[4])

    assert record.lines() == ["[e1] title: Song 4"]

