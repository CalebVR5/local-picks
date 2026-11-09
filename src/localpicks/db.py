"""SQLite connection and schema setup."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

SCHEMA_VERSION = 1


class SchemaVersionError(Exception):
    """The database was created by a different schema version."""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database, creating its folder if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the schema on an empty database. Safe to call repeatedly."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    if version != 0:
        raise SchemaVersionError(
            f"Database is at schema v{version}; this code expects v{SCHEMA_VERSION}."
        )
    schema = resources.files("localpicks").joinpath("schema.sql").read_text("utf-8")
    conn.executescript(schema)
