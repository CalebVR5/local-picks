"""Load machine-specific settings from a TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_ENV_VAR = "LOCALPICKS_CONFIG"
DEFAULT_CONFIG_NAME = "config.toml"
# The repository root: src/localpicks/config.py -> local-picks/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ALLOWED_KEYS = {
    "paths": {"library", "data_dir", "cache_dir", "exports_dir", "labels_dir", "fma"},
    "llm": {"model", "host"},
}


class ConfigError(Exception):
    """The config file is missing or invalid."""


@dataclass(frozen=True)
class Config:
    library_path: Path | None
    data_dir: Path
    cache_dir: Path
    exports_dir: Path
    labels_dir: Path
    llm_model: str
    llm_host: str
    fma_path: Path | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "localpicks.db"

    @property
    def clap_index_path(self) -> Path:
        return self.data_dir / "clap.faiss"


def load_config(path: Path | str | None = None) -> Config:
    """Load settings from `path`, $LOCALPICKS_CONFIG, ./config.toml, or the
    project folder's config.toml, in that order.

    A named file must exist. With no file found, the defaults apply, rooted at
    the project folder, so a command run from another folder never creates a
    stray empty database there.
    """
    named = path if path is not None else os.environ.get(CONFIG_ENV_VAR)
    if named:
        config_path = Path(named).expanduser()
    elif Path(DEFAULT_CONFIG_NAME).is_file():
        config_path = Path(DEFAULT_CONFIG_NAME)
    else:
        config_path = PROJECT_ROOT / DEFAULT_CONFIG_NAME

    if config_path.is_file():
        try:
            raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{config_path}: {exc}") from exc
    elif named:
        raise ConfigError(f"Config file not found: {config_path}")
    else:
        raw = {}

    _reject_unknown_keys(raw, config_path)
    base = config_path.resolve().parent
    paths = raw.get("paths", {})
    llm = raw.get("llm", {})
    library = paths.get("library")
    fma = paths.get("fma")

    return Config(
        library_path=_resolve(library, base) if library else None,
        data_dir=_resolve(paths.get("data_dir", "data"), base),
        cache_dir=_resolve(paths.get("cache_dir", "data/cache"), base),
        exports_dir=_resolve(paths.get("exports_dir", "exports"), base),
        labels_dir=_resolve(paths.get("labels_dir", "labels"), base),
        llm_model=llm.get("model", "qwen2.5:7b"),
        llm_host=llm.get("host", "http://localhost:11434"),
        fma_path=_resolve(fma, base) if fma else None,
    )


def _resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _reject_unknown_keys(raw: dict, config_path: Path) -> None:
    for section, values in raw.items():
        if section not in _ALLOWED_KEYS:
            raise ConfigError(f"{config_path}: unknown section [{section}]")
        unknown = set(values) - _ALLOWED_KEYS[section]
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ConfigError(f"{config_path}: unknown keys in [{section}]: {names}")
