"""The 100-track hand-label sheet and its checker.

The sheet holds only what a listener needs to find and play each track: no
CLAP tags or LLM answers, so they cannot steer the labels. Fields use the same
labels and limits as enrichment, so the two can be compared directly.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from localpicks.enrich import ENERGY, LIST_LIMITS, UNKNOWN, Vocabulary, batch_order

SIZE = 100
POOL = 200  # labels come from the evaluation tracks: the first 200 of the batch order
SEPARATOR = ";"
LABEL_FIELDS = ("moods", "energy", "style", "instrumentation")
COLUMNS = ("track_id", "title", "soundtrack", "file_path", *LABEL_FIELDS, "notes")


@dataclass(frozen=True)
class HandLabel:
    track_id: int
    moods: tuple[str, ...]
    energy: str
    style: str
    instrumentation: tuple[str, ...]


def choose(track_ids: list[int]) -> list[int]:
    """The first SIZE tracks of the batch order, all inside the evaluation pool."""
    return batch_order(track_ids)[:SIZE]


def write_sheet(conn: sqlite3.Connection, track_ids: list[int], path: Path) -> bool:
    """Write the blank sheet. Never overwrites one that already exists."""
    if path.exists():
        return False
    info = {r["track_id"]: r for r in conn.execute(
        "SELECT track_id, title, soundtrack, file_path FROM tracks")}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for tid in track_ids:
            row = info[tid]
            writer.writerow([tid, row["title"], row["soundtrack"] or "", row["file_path"],
                             "", "", "", "", ""])  # fmt: skip
    return True


def write_guide(vocab: Vocabulary, path: Path) -> None:
    lines = [
        "How to fill in hand_labels.csv",
        "",
        "Listen to each track, then fill in the four label columns using only the",
        "words below. Separate several labels with a semicolon, e.g. calm;mysterious.",
        f"Write {UNKNOWN} when you cannot tell. Leave a whole row blank to skip it for now.",
        "",
        f"moods (1 to {LIST_LIMITS['moods']}): " + ", ".join(vocab.moods),
        "energy (exactly 1): " + ", ".join(ENERGY),
        "style (exactly 1): " + ", ".join(vocab.styles),
        f"instrumentation (1 to {LIST_LIMITS['instrumentation']}): "
        + ", ".join(vocab.instruments),
        "",
        "notes is free text and is not scored.",
        "Check your work any time with: uv run localpicks label-check",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _split(text: str) -> tuple[str, ...]:
    return tuple(p.strip().lower() for p in text.split(SEPARATOR) if p.strip())


def read_sheet(path: Path, vocab: Vocabulary) -> tuple[dict[int, HandLabel], list[str]]:
    """The labelled rows, plus one message per problem. Blank rows are skipped."""
    labels: dict[int, HandLabel] = {}
    problems: list[str] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            values = {f: _split(row.get(f) or "") for f in LABEL_FIELDS}
            if not any(values.values()):
                continue
            where = f"row {line} (track {row['track_id']})"
            found = []
            for field in LABEL_FIELDS:
                given = values[field]
                allowed = (*vocab.allowed(field), UNKNOWN)
                most = LIST_LIMITS.get(field, 1)
                if not given:
                    found.append(f"{where}: {field} is empty")
                if len(given) > most:
                    found.append(f"{where}: {field} has {len(given)} labels, at most {most}")
                if len(set(given)) != len(given):
                    found.append(f"{where}: {field} repeats a label")
                if UNKNOWN in given and len(given) > 1:
                    found.append(f"{where}: {field}: {UNKNOWN} must stand alone")
                found += [f"{where}: {field}: '{v}' is not an allowed label"
                          for v in given if v not in allowed]  # fmt: skip
            problems += found
            if not found:
                tid = int(row["track_id"])
                labels[tid] = HandLabel(tid, values["moods"], values["energy"][0],
                                        values["style"][0], values["instrumentation"])  # fmt: skip
    return labels, problems
