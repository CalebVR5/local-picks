import numpy as np
import pytest

from localpicks.cli import main
from localpicks.db import connect, init_db
from localpicks.search import (
    SearchError,
    build_index,
    find_seeds,
    get_seed_by_id,
    load_index,
    nearest_tracks,
)
from localpicks.store import embedding_path

MODEL = "fake/model"
VECTORS = {
    "Alpha": [1.0, 0.0, 0.0],
    "Alpha (Remix)": [0.95, 0.31, 0.0],
    "Beta": [0.0, 1.0, 0.0],
    "Gamma": [-0.2, 0.0, 1.0],
}


def add_track(conn, cache, title, vector, track_id=None):
    file_hash = f"hash-{title}"
    new_id = conn.execute(
        "INSERT INTO tracks (track_id, file_path, file_hash, title, soundtrack)"
        " VALUES (?, ?, ?, ?, 'OST')",
        (track_id, f"{title}.flac", file_hash, title),
    ).lastrowid
    conn.execute(
        "INSERT INTO audio_features (track_id, mfcc_vector, bpm) VALUES (?, x'00', 120)",
        (new_id,),
    )
    if vector is not None:
        path = embedding_path(cache, MODEL, file_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.array(vector, dtype=np.float32)
        np.save(path, array / np.linalg.norm(array))
    conn.commit()
    return new_id


@pytest.fixture
def setup(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    cache = tmp_path / "cache"
    for title, vector in VECTORS.items():
        add_track(conn, cache, title, vector)
    index_path = tmp_path / "test.faiss"
    build_index(conn, cache, MODEL, index_path)
    yield conn, cache, index_path
    conn.close()


def titles(results):
    return [item.title for item in results]


def test_results_are_ordered_and_exclude_the_seed(setup):
    conn, _, index_path = setup
    seed = find_seeds(conn, "Alpha")[0]

    results = nearest_tracks(conn, load_index(index_path), seed, 2)

    assert titles(results) == ["Alpha (Remix)", "Beta"]
    assert results[0].similarity == pytest.approx(0.95, abs=0.01)
    assert results[0].bpm == 120


def test_count_larger_than_library_returns_all_others(setup):
    conn, _, index_path = setup
    seed = find_seeds(conn, "Beta")[0]

    assert len(nearest_tracks(conn, load_index(index_path), seed, 50)) == 3


def test_exact_title_beats_partial_match(setup):
    conn, _, _ = setup

    assert [row["title"] for row in find_seeds(conn, "alpha")] == ["Alpha"]


def test_partial_title_can_match_several(setup):
    conn, _, _ = setup

    assert len(find_seeds(conn, "alph")) == 2


def test_rebuild_includes_new_tracks(setup):
    conn, cache, index_path = setup
    add_track(conn, cache, "Delta", [1.0, 0.0, 0.1])

    assert build_index(conn, cache, MODEL, index_path) == 5
    seed = find_seeds(conn, "Delta")[0]
    assert titles(nearest_tracks(conn, load_index(index_path), seed, 1)) == ["Alpha"]


def test_track_without_embedding_is_left_out(setup):
    conn, cache, index_path = setup
    add_track(conn, cache, "No Vector", None)

    assert build_index(conn, cache, MODEL, index_path) == 4
    assert find_seeds(conn, "No Vector") == []


def test_track_removed_after_indexing_is_not_returned(setup):
    conn, _, index_path = setup
    conn.execute("DELETE FROM tracks WHERE title = 'Alpha (Remix)'")
    conn.commit()
    seed = find_seeds(conn, "Alpha")[0]

    results = nearest_tracks(conn, load_index(index_path), seed, 2)

    assert titles(results) == ["Beta", "Gamma"]


def test_unknown_track_id_is_an_error(setup):
    conn, _, _ = setup

    with pytest.raises(SearchError):
        get_seed_by_id(conn, 9999)


def test_build_without_embeddings_is_an_error(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)

    with pytest.raises(SearchError):
        build_index(conn, tmp_path / "cache", MODEL, tmp_path / "x.faiss")
    conn.close()


def test_missing_index_is_an_error(tmp_path):
    with pytest.raises(SearchError):
        load_index(tmp_path / "absent.faiss")


@pytest.fixture
def config_file(tmp_path):
    data = tmp_path / "state"
    conn = connect(data / "localpicks.db")
    init_db(conn)
    for title, vector in VECTORS.items():
        add_track(conn, data / "cache", title, vector)
    conn.close()
    path = tmp_path / "config.toml"
    path.write_text('[paths]\ndata_dir = "state"\ncache_dir = "state/cache"\n')
    return path, data


def test_cli_ambiguous_seed_lists_choices(config_file, capsys, monkeypatch):
    path, data = config_file
    monkeypatch.setattr("localpicks.store.CLAP_MODEL_ID", MODEL)
    assert main(["--config", str(path), "build-index"]) == 0

    assert main(["--config", str(path), "recommend", "--seed", "alph"]) == 1

    assert "--track-id" in capsys.readouterr().err


def test_cli_prints_ranked_results(config_file, capsys, monkeypatch):
    path, _ = config_file
    monkeypatch.setattr("localpicks.store.CLAP_MODEL_ID", MODEL)
    main(["--config", str(path), "build-index"])

    code = main(["--config", str(path), "recommend", "--seed", "Alpha", "--count", "1",
                 "--audio-only"])

    output = capsys.readouterr().out
    assert code == 0
    assert "1. 0.9" in output and "Alpha (Remix)" in output


def test_cli_without_index_reports_an_error(config_file, capsys):
    path, _ = config_file

    code = main(["--config", str(path), "recommend", "--seed", "Alpha"])

    assert code == 1
    assert "build-index" in capsys.readouterr().err
