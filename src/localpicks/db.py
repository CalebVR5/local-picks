"""SQLite connection, schema setup and upgrades."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

SCHEMA_VERSION = 2

# Upgrade scripts by the version they start from. Each ends at the next version.
_UPGRADES = {
    1: """
BEGIN;
CREATE TABLE listens (
    listen_id      INTEGER PRIMARY KEY,
    track_id       INTEGER NOT NULL
                   REFERENCES tracks(track_id) ON DELETE CASCADE,
    request_id     INTEGER REFERENCES rec_log(request_id) ON DELETE SET NULL,
    seed_track_id  INTEGER REFERENCES tracks(track_id) ON DELETE SET NULL,
    source         TEXT NOT NULL,
    seconds_heard  REAL NOT NULL CHECK (seconds_heard >= 0),
    clip_seconds   REAL NOT NULL CHECK (clip_seconds > 0),
    skipped        INTEGER NOT NULL CHECK (skipped IN (0, 1)),
    listened_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_listens_track_id ON listens(track_id);
PRAGMA user_version = 2;
COMMIT;
""",
}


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
    """Create the schema on an empty database, or upgrade an older one.

    Safe to call repeatedly. Upgrades only add tables, so existing rows are kept.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    if version == 0:
        schema = resources.files("localpicks").joinpath("schema.sql").read_text("utf-8")
        conn.executescript(schema)
        return
    if version > SCHEMA_VERSION or version not in _UPGRADES:
        raise SchemaVersionError(
            f"Database is at schema v{version}; this code expects v{SCHEMA_VERSION}."
        )
    while version < SCHEMA_VERSION:
        conn.executescript(_UPGRADES[version])
        version = conn.execute("PRAGMA user_version").fetchone()[0]
