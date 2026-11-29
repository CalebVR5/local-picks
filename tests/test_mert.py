import numpy as np
import pytest

from localpicks.db import connect, init_db
from localpicks.evaluate import Representation, load_model, neighbour_agreement
from localpicks.indexing import average_embedding
from localpicks.store import SearchError, embedding_path, load_embedding


def unit_rows(vectors):
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def test_average_embedding_keeps_layers_separate():
    # Two windows, two layers: each layer is averaged across windows on its own.
    windows = np.array([[[3.0, 0.0], [0.0, 1.0]], [[0.0, 4.0], [0.0, 2.0]]])

    result = average_embedding(windows)

    assert result.shape == (2, 2)
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert result[0] == pytest.approx(unit_rows([1.0, 1.0]))
    assert result[1] == pytest.approx([0.0, 1.0])


def test_load_embedding_handles_single_and_layered_vectors(tmp_path):
    single = tmp_path / "single.npy"
    layered = tmp_path / "layered.npy"
    np.save(single, np.array([3.0, 4.0], dtype=np.float32))
    np.save(layered, np.array([[2.0, 0.0], [0.0, 5.0]], dtype=np.float32))

    assert load_embedding(single) == pytest.approx([0.6, 0.8])
    # Layers are unit-normalized before averaging, so scale does not matter.
    assert load_embedding(layered) == pytest.approx(unit_rows([1.0, 1.0]))
    assert load_embedding(layered, layer=1) == pytest.approx([0.0, 1.0])
    with pytest.raises(ValueError):
        load_embedding(single, layer=0)


def labelled(vectors):
    return Representation("test", list(range(1, len(vectors) + 1)), unit_rows(vectors))


def test_agreement_ignores_versions_of_the_same_song():
    # Track 2 is a version of track 1, so each must skip past the other.
    rep = labelled([[1, 0], [1, 0.01], [1, 0.3], [1, 0.35]])
    labels = {1: "a", 2: "a", 3: "b", 4: "b"}

    grouped = neighbour_agreement(rep, labels, "franchise", groups={1: "g", 2: "g"})
    ungrouped = neighbour_agreement(rep, labels, "franchise", groups={})

    # Grouped: 1 -> 3 and 2 -> 3 miss; 3 -> 4 and 4 -> 3 hit.
    assert grouped.queries == 4
    assert grouped.accuracy == pytest.approx(0.5)
    assert ungrouped.accuracy == pytest.approx(1.0)


def test_agreement_within_scope_and_chance():
    rep = labelled([[1, 0], [1, 0.1], [0.9, 0.2], [1, 0.05]])
    labels = {1: "a", 2: "b", 3: "a", 4: "b"}
    scope = {1: "x", 2: "y", 3: "x", 4: "y"}

    result = neighbour_agreement(rep, labels, "franchise", groups={}, within=scope)

    # Only one other track shares each scope, and it always has the same label.
    assert (result.accuracy, result.chance) == (1.0, 1.0)


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "test.db")
    init_db(connection)
    for track_id in (1, 2):
        connection.execute(
            "INSERT INTO tracks (track_id, file_path, file_hash, title) VALUES (?, ?, ?, ?)",
            (track_id, f"{track_id}.mp3", f"hash{track_id}", f"Track {track_id}"),
        )
    connection.commit()
    yield connection
    connection.close()


def test_load_model_requires_every_embedding(conn, tmp_path):
    for track_id in (1, 2):
        conn.execute(
            "INSERT INTO audio_features (track_id, mfcc_vector) VALUES (?, ?)",
            (track_id, np.zeros(2, dtype=np.float32).tobytes()),
        )
    hashes = dict(conn.execute("SELECT track_id, file_hash FROM tracks").fetchall())
    path = embedding_path(tmp_path, "m/x", hashes[1])
    path.parent.mkdir(parents=True)
    np.save(path, np.ones((3, 2), dtype=np.float32))

    with pytest.raises(SearchError, match="1 of 2"):
        load_model(conn, tmp_path, "m/x", "MERT")

    np.save(embedding_path(tmp_path, "m/x", hashes[2]), np.ones((3, 2), dtype=np.float32))
    result = load_model(conn, tmp_path, "m/x", "MERT")
    assert result.vectors.shape == (2, 2)
