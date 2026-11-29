import numpy as np
import pytest

from localpicks import fma


def write_tracks_csv(fma_dir, rows):
    path = fma_dir / "fma_metadata" / "tracks.csv"
    path.parent.mkdir(parents=True)
    lines = [
        ",album,set,set,track",
        ",title,split,subset,genre_top",
        "track_id,,,,",
    ] + [f"{tid},x,{split},{subset},{genre}" for tid, split, subset, genre in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_clips_keeps_the_small_subset(tmp_path):
    write_tracks_csv(tmp_path, [
        (2, "training", "small", "Hip-Hop"),
        (3, "test", "medium", "Pop"),
        (1234, "test", "small", "Rock"),
    ])  # fmt: skip

    clips = fma.read_clips(tmp_path)

    assert [(c.track_id, c.split, c.genre) for c in clips] == [
        (2, "training", "Hip-Hop"), (1234, "test", "Rock"),
    ]  # fmt: skip
    assert clips[1].path == tmp_path / "fma_small" / "001" / "001234.mp3"


def test_knn_takes_the_majority_and_breaks_ties_by_nearest(monkeypatch):
    monkeypatch.setattr(fma, "NEIGHBOURS", 2)
    train = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    labels = np.array(["a", "b", "b"])

    # Neighbours of [1, 0] are "a" then "b": a tie, so the nearest ("a") wins.
    assert fma.knn_accuracy(train, labels, np.array([[1.0, 0.0]]), np.array(["a"])) == 1.0
    # Neighbours of [0.2, 1] are both "b".
    assert fma.knn_accuracy(train, labels, np.array([[0.2, 1.0]]), np.array(["b"])) == 1.0


def test_genre_accuracy_on_separable_genres(tmp_path):
    rng = np.random.default_rng(0)
    clips, vectors = [], []
    for index in range(120):
        genre = ["Rock", "Folk", "Jazz"][index % 3]
        split = "test" if index % 4 == 0 else "training"
        clips.append(fma.Clip(index, genre, split, tmp_path / f"{index}.mp3"))
        centre = np.eye(3)[index % 3] * 5
        vectors.append(centre + rng.normal(scale=0.3, size=3))
    matrix = np.array(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

    score = fma.genre_accuracy("test", clips, matrix)

    assert (score.train, score.test) == (90, 30)
    assert score.logistic_accuracy == pytest.approx(1.0)
    assert score.knn_accuracy == pytest.approx(1.0)
