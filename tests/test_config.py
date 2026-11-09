import pytest

from localpicks.config import ConfigError, load_config


def test_defaults_apply_without_a_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCALPICKS_CONFIG", raising=False)

    config = load_config()

    assert config.library_path is None
    assert config.db_path == tmp_path.resolve() / "data" / "localpicks.db"


def test_relative_paths_resolve_from_the_config_folder(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text('[paths]\nlibrary = "/music"\ndata_dir = "state"\n')

    config = load_config(path)

    assert str(config.library_path) == "/music"
    assert config.data_dir == tmp_path.resolve() / "state"


def test_named_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.toml")


@pytest.mark.parametrize(
    "text", ['[paths]\nlibary = "/typo"\n', '[other]\nkey = 1\n', "not toml ="]
)
def test_invalid_config_is_rejected(tmp_path, text):
    path = tmp_path / "bad.toml"
    path.write_text(text)

    with pytest.raises(ConfigError):
        load_config(path)
