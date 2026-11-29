import numpy as np
import pytest

from localpicks import zero_shot
from localpicks.db import connect, init_db
from localpicks.naming import Descriptor, name_clusters

PROMPTS = """
version = "test"
[mood]
calm = "calm music"
tense = "tense music"
[style]
rock = "rock music"
jazz = "jazz"
[instrument]
piano = "piano"
"""


def scores(raw):
    prompts = zero_shot.load_prompts(PROMPTS)
    return zero_shot.Scores(
        prompts.version, list(range(1, len(raw) + 1)), prompts.categories, prompts.labels,
        np.array(raw, dtype=np.float32),
    )  # fmt: skip


def test_prompts_load_in_category_order():
    prompts = zero_shot.load_prompts(PROMPTS)

    assert prompts.version == "test"
    assert prompts.categories == ["mood", "mood", "style", "style", "instrument"]
    assert prompts.labels[2:4] == ["rock", "jazz"]


def test_shipped_prompts_cover_every_category():
    prompts = zero_shot.load_prompts()

    assert set(prompts.categories) == set(zero_shot.CATEGORIES)
    assert len(prompts.prompts) >= 50
    assert len(set(prompts.labels)) == len(prompts.labels)


def test_standardizing_removes_prompt_bias():
    # "rock" scores high for every track; only its relative order should count.
    raw = [[0.1, 0.0, 0.9, 0.0, 0.0], [0.0, 0.1, 0.8, 0.5, 0.0], [0.05, 0.05, 0.85, 0.2, 0.0]]

    z = zero_shot.standardize(np.array(raw))

    assert np.allclose(z.mean(axis=0), 0.0)
    assert np.allclose(z[:, 4], 0.0)  # a constant prompt does not divide by zero


def test_tags_need_the_threshold_and_are_capped_per_category(monkeypatch):
    monkeypatch.setattr(zero_shot, "TAGS_PER_CATEGORY", 1)
    raw = [[1.0, 0.0, 1.0, 1.0, 0.0]] + [[0.0, 0.0, 0.0, 0.0, 0.0]] * 9

    tags = zero_shot.select_tags(scores(raw))

    assert [t.value for t in tags[0]] == ["mood:calm", "style:rock"]
    assert all(not track for track in tags[1:])
    assert tags[0][0].z == pytest.approx(3.0)


def test_store_replaces_previous_tags(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    for track_id in (1, 2):
        conn.execute(
            "INSERT INTO tracks (track_id, file_path, file_hash) VALUES (?, ?, ?)",
            (track_id, f"{track_id}.mp3", f"h{track_id}"),
        )
    conn.execute("INSERT INTO evidence (track_id, type, value) VALUES (1, 'file_tag', 'kept')")
    s = scores([[1.0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    tag = zero_shot.Tag("mood", "calm", 1.0, 1.0)

    zero_shot.store_tags(conn, s, [[tag], []])
    zero_shot.store_tags(conn, s, [[tag], []])

    rows = conn.execute("SELECT type, value FROM evidence ORDER BY type").fetchall()
    assert [tuple(r) for r in rows] == [("file_tag", "kept"), ("zero_shot_tag", "mood:calm")]


def test_cluster_tags_rank_by_mean_z():
    s = scores([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0]])

    ranked = zero_shot.cluster_tags(s, [1, 2, 3, 4], np.array([0, 0, 1, -1]))

    assert ranked[0][0] == ("mood", "calm")
    assert set(ranked) == {0, 1}


def test_tag_names_lead_with_two_categories_and_stay_unique():
    audio = [Descriptor("loud", 0.4), Descriptor("fast", 0.3)]
    tags = {
        0: [("style", "techno"), ("style", "electronic"), ("mood", "tense")],
        1: [("style", "electronic"), ("style", "techno"), ("mood", "tense")],
    }

    names = name_clusters({0: audio, 1: audio}, tags)

    assert names[0] == "Techno, tense · loud"
    assert names[1] == "Electronic, tense · loud"
