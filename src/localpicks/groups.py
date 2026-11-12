"""Title groups: tracks that are versions of the same song.

Groups are the answer key for the same-song test. The rules here make a
conservative first pass. When unsure they keep tracks apart, because a false
pair corrupts the test while a missed pair only makes it smaller. A person then
reviews the CSV, and `apply_groups` loads the reviewed file.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from localpicks.scanner import MARIO_KART_WORLD_ALBUM
from localpicks.subset import title_key

REVIEW_COLUMNS = ["track_id", "soundtrack", "title", "suggested_group", "group", "note"]

_PARENTHETICAL = re.compile(r"\(([^()]*)\)")
# Parentheticals in Smash titles that mark a version, not a different song.
SMASH_VERSION_NOTES = {
    "64",
    "ac version",
    "band performance",
    "bass",
    "brawl",
    "brawl mix",
    "drums",
    "for 3ds / wii u",
    "guitar",
    "instrumental",
    "jp",
    "melee",
    "piano & guitar",
    "pinch",
    "short",
    "splatfest version",
    "subspace emissary version",
    "trumpet",
    "unused",
    "vocal mix",
    "vocals",
}


class GroupFileError(Exception):
    """The reviewed group file does not match the database."""


def suggest_group(title: str, soundtrack: str | None, source_label: str | None) -> str:
    """Return a key shared by tracks that look like versions of one song."""
    if soundtrack and soundtrack.startswith(MARIO_KART_WORLD_ALBUM):
        # Every parenthetical is a style, section or the source game, and the
        # game is already in source_label. The same name from two games, such
        # as "Ground BGM", is two different songs, so the game stays in the key.
        stem = _normalize(_PARENTHETICAL.sub(" ", title))
        game = (source_label or "Mario Kart World").casefold()
        return f"{stem} | {game}"

    def drop_versions(match: re.Match) -> str:
        note = match.group(1)
        return " " if note.casefold() in SMASH_VERSION_NOTES else f" {note} "

    return _normalize(_PARENTHETICAL.sub(drop_versions, title))


def write_review_file(conn: sqlite3.Connection, path: Path, force: bool = False) -> int:
    """Write suggested groups for review. Return the number of repeated groups.

    An existing file holds a person's decisions, so it is never overwritten
    unless `force` is set.
    """
    if path.exists() and not force:
        raise GroupFileError(f"{path} already exists; it may hold your edits.")

    tracks = conn.execute(
        "SELECT track_id, title, soundtrack, source_label FROM tracks ORDER BY track_id"
    ).fetchall()
    suggested = {
        row["track_id"]: suggest_group(row["title"], row["soundtrack"], row["source_label"])
        for row in tracks
    }
    sizes: dict[str, int] = defaultdict(int)
    for key in suggested.values():
        sizes[key] += 1

    # Tracks whose bare names match but whose groups differ, to check by ear.
    groups_by_name: dict[str, set[str]] = defaultdict(set)
    for row in tracks:
        groups_by_name[title_key(row["title"])].add(suggested[row["track_id"]])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(REVIEW_COLUMNS)
        for row in tracks:
            key = suggested[row["track_id"]]
            others = sorted(groups_by_name[title_key(row["title"])] - {key})
            note = f"same name as: {'; '.join(others)}" if others else ""
            writer.writerow(
                [
                    row["track_id"],
                    row["soundtrack"],
                    row["title"],
                    key,
                    key if sizes[key] > 1 else "",
                    note,
                ]
            )
    return sum(1 for size in sizes.values() if size > 1)


def apply_groups(conn: sqlite3.Connection, path: Path) -> tuple[int, int]:
    """Load the reviewed `group` column into tracks.title_group.

    Returns (groups with 2+ tracks, tracks in them).
    """
    if not path.exists():
        raise GroupFileError(f"No group file at {path}. Run `groups-suggest` first.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "group" not in rows[0] or "track_id" not in rows[0]:
        raise GroupFileError(f"{path} needs track_id and group columns.")

    known = {row[0] for row in conn.execute("SELECT track_id FROM tracks")}
    assignments: dict[int, str | None] = {}
    for line, row in enumerate(rows, start=2):
        try:
            track_id = int(row["track_id"])
        except ValueError:
            raise GroupFileError(f"{path}:{line}: bad track_id {row['track_id']!r}")
        if track_id not in known:
            raise GroupFileError(f"{path}:{line}: track {track_id} is not in the database")
        assignments[track_id] = (row["group"] or "").strip() or None

    with conn:
        conn.execute("UPDATE tracks SET title_group = NULL")
        conn.executemany(
            "UPDATE tracks SET title_group = ? WHERE track_id = ?",
            [(group, track_id) for track_id, group in assignments.items()],
        )
    return count_groups(conn)


def count_groups(conn: sqlite3.Connection) -> tuple[int, int]:
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size), 0) FROM (SELECT COUNT(*) AS size"
        " FROM tracks WHERE title_group IS NOT NULL GROUP BY title_group"
        " HAVING COUNT(*) > 1)"
    ).fetchone()
    return row[0], row[1]


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()
