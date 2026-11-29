"""Scan the music library into the `tracks` table.

Paths are stored relative to the library root, so the database survives the
drive mounting somewhere else. Each scan runs in one transaction: an interrupted
scan, such as the SSD disconnecting, leaves the database as it was.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import mutagen
from mutagen import MutagenError

AUDIO_EXTENSIONS = {".mp3", ".flac", ".wav"}
MIN_DURATION_SECONDS = 60.0

REASON_TOO_SHORT = "under_60_seconds"
REASON_UNREADABLE = "unreadable"
REASON_REVIEWED = "removed_in_review"

# Tables computed from the audio, which go stale when a file's contents change.
_DERIVED_TABLES = ("audio_features", "clusters", "enrichment", "evidence")

_VOLUME_FOLDER = re.compile(r"^Vol\. \d+ - (.+)$")
_PARENTHETICAL = re.compile(r"\(([^()]*)\)")
MARIO_KART_WORLD_ALBUM = "Mario Kart World"
# Trailing parentheticals in Mario Kart World titles that are not source games.
_NOT_A_GAME = {
    "Extended",
    "Final Lap",
    "Finale",
    "Inside the Screen",
    "Intro",
    "Knockout Tour",
    "Lap 2 Intro",
    "Loop",
    "Medley",
    "Melody Only",
    "On the Water",
    "Rainbow Road",
    "Space Station",
    "v2",
}

ProgressFn = Callable[[int, int], None]


class ScanError(Exception):
    """The scan cannot run, or would not be safe to apply."""


@dataclass(frozen=True)
class TrackInfo:
    title: str
    composer: str | None
    soundtrack: str | None
    source_label: str | None
    year: int | None
    duration_seconds: float


@dataclass(frozen=True)
class Removal:
    file_path: str
    reason: str
    duration_seconds: float | None = None
    title: str | None = None
    soundtrack: str | None = None


@dataclass
class ScanReport:
    files_found: int = 0
    added: int = 0
    changed: int = 0
    moved: int = 0
    unchanged: int = 0
    deleted: int = 0
    removals: list[Removal] = field(default_factory=list)

    def count_removed(self, reason: str) -> int:
        return sum(1 for removal in self.removals if removal.reason == reason)


def discover_audio_files(library: Path) -> Iterator[Path]:
    """Yield audio files in a stable order, skipping hidden and `._` files."""

    def fail(error: OSError) -> None:
        raise ScanError(f"Could not read the library: {error}") from error

    for folder, subfolders, files in os.walk(library, onerror=fail):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for name in sorted(files):
            path = Path(folder) / name
            if not name.startswith(".") and path.suffix.lower() in AUDIO_EXTENSIONS:
                yield path


def hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_track_info(path: Path, relative_path: str) -> TrackInfo | None:
    """Read tags and duration, or return None if the file cannot be parsed."""
    try:
        audio = mutagen.File(path, easy=True)
    except (MutagenError, OSError):
        return None
    if audio is None or audio.info is None:
        return None

    tags = audio.tags or {}
    title = _first_tag(tags, "title") or path.stem
    soundtrack = _first_tag(tags, "album")
    return TrackInfo(
        title=title,
        composer=_first_tag(tags, "composer"),
        soundtrack=soundtrack,
        source_label=source_label(relative_path, title, soundtrack),
        year=_parse_year(_first_tag(tags, "date")),
        duration_seconds=audio.info.length,
    )


def source_label(relative_path: str, title: str, soundtrack: str | None) -> str | None:
    """Return the weak franchise or source-game label, if the file has one."""
    for part in Path(relative_path).parts[:-1]:
        match = _VOLUME_FOLDER.match(part)
        if match:
            return match.group(1)

    if soundtrack and soundtrack.startswith(MARIO_KART_WORLD_ALBUM):
        groups = _PARENTHETICAL.findall(title)
        if groups and groups[-1] not in _NOT_A_GAME:
            return groups[-1]
    return None


def scan_library(
    conn: sqlite3.Connection,
    library: Path,
    min_duration: float = MIN_DURATION_SECONDS,
    progress: ProgressFn | None = None,
    excluded: frozenset[str] = frozenset(),
) -> ScanReport:
    """Bring the `tracks` table in line with the files in `library`.

    `excluded` holds relative paths a reviewer removed; they are left out
    like short tracks, and deleted if already in the table."""
    if not library.is_dir():
        raise ScanError(f"Library folder not found (is the drive mounted?): {library}")

    files = list(discover_audio_files(library))
    if not files:
        raise ScanError(f"No audio files found in {library}; nothing was changed.")

    existing = {
        row["file_path"]: (row["track_id"], row["file_hash"])
        for row in conn.execute("SELECT track_id, file_path, file_hash FROM tracks")
    }
    report = ScanReport(files_found=len(files))
    # (relative path, hash, info) for each file needing a database write.
    pending: list[tuple[str, str, TrackInfo]] = []
    kept: set[str] = set()

    for index, path in enumerate(files, start=1):
        relative = path.relative_to(library).as_posix()
        if relative in excluded:
            report.removals.append(Removal(relative, REASON_REVIEWED))
            if progress:
                progress(index, len(files))
            continue
        outcome = _examine(path, relative, existing, min_duration, report)
        if outcome == "keep":
            kept.add(relative)
        elif outcome is not None:
            pending.append(outcome)
            kept.add(relative)
        if progress:
            progress(index, len(files))

    stale = {path: existing[path] for path in existing.keys() - kept}
    with conn:
        for relative, file_hash, info in pending:
            if relative in existing:
                track_id = existing[relative][0]
                _write_track(conn, track_id, relative, file_hash, info)
                for table in _DERIVED_TABLES:
                    conn.execute(f"DELETE FROM {table} WHERE track_id = ?", (track_id,))
                report.changed += 1
            elif (moved_id := _claim_moved(stale, file_hash)) is not None:
                _write_track(conn, moved_id, relative, file_hash, info)
                report.moved += 1
            else:
                _insert_track(conn, relative, file_hash, info)
                report.added += 1
        for track_id, _ in stale.values():
            conn.execute("DELETE FROM tracks WHERE track_id = ?", (track_id,))
            report.deleted += 1
    return report


def write_removal_log(removals: list[Removal], path: Path) -> None:
    """Write every file left out of the working library to a CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["file_path", "reason", "duration_seconds", "title", "soundtrack"]
        )
        for item in removals:
            duration = (
                "" if item.duration_seconds is None else f"{item.duration_seconds:.2f}"
            )
            writer.writerow(
                [item.file_path, item.reason, duration, item.title, item.soundtrack]
            )


def _examine(path, relative, existing, min_duration, report):
    """Classify one file: "keep", a pending write, or None if left out."""
    try:
        file_hash = hash_file(path)
    except OSError:
        report.removals.append(Removal(relative, REASON_UNREADABLE))
        # A transient read error must not delete an already-indexed track.
        return "keep" if relative in existing else None

    if relative in existing and existing[relative][1] == file_hash:
        report.unchanged += 1
        return "keep"

    info = read_track_info(path, relative)
    if info is None:
        report.removals.append(Removal(relative, REASON_UNREADABLE))
        return None
    if info.duration_seconds < min_duration:
        report.removals.append(
            Removal(
                relative,
                REASON_TOO_SHORT,
                info.duration_seconds,
                info.title,
                info.soundtrack,
            )
        )
        return None
    return relative, file_hash, info


def _claim_moved(stale: dict, file_hash: str) -> int | None:
    """Take a stale row with this hash, so a moved file keeps its track_id."""
    for path, (track_id, stale_hash) in stale.items():
        if stale_hash == file_hash:
            del stale[path]
            return track_id
    return None


def _insert_track(conn, relative: str, file_hash: str, info: TrackInfo) -> None:
    conn.execute(
        "INSERT INTO tracks (file_path, file_hash, title, composer, soundtrack,"
        " source_label, year, duration_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (relative, file_hash, *_values(info)),
    )


def _write_track(conn, track_id, relative: str, file_hash: str, info: TrackInfo):
    conn.execute(
        "UPDATE tracks SET file_path = ?, file_hash = ?, title = ?, composer = ?,"
        " soundtrack = ?, source_label = ?, year = ?, duration_seconds = ?"
        " WHERE track_id = ?",
        (relative, file_hash, *_values(info), track_id),
    )


def _values(info: TrackInfo) -> tuple:
    return (
        info.title,
        info.composer,
        info.soundtrack,
        info.source_label,
        info.year,
        info.duration_seconds,
    )


def _first_tag(tags, key: str) -> str | None:
    values = tags.get(key)
    if not values:
        return None
    return str(values[0]).strip() or None


def _parse_year(value: str | None) -> int | None:
    match = re.match(r"\d{4}", value or "")
    return int(match.group()) if match else None
