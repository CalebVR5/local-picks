"""The human-assisted review of likely duplicates and short fragments.

Three kinds of flag, most certain first:
  identical audio  two files whose MERT or CLAP embeddings match exactly
  near duplicate   two files nearly identical in MERT or CLAP (another mix,
                   language or medley of one recording)
  short fragment   a track that survived the 60 s cut but is under 90 s

Each flagged track gets one row; the two tracks of a pair share a flag_id and
sit next to each other. The reviewer writes keep or remove in `decision`
(blank means not reviewed yet) and an optional note. Nothing is removed from
the library until the decisions are applied.
"""

from __future__ import annotations

import csv
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IDENTICAL = 0.999
NEAR = {"MERT": 0.99, "CLAP": 0.98}
FRAGMENT_SECONDS = 90.0
DECISIONS = ("keep", "remove")
COLUMNS = ("flag_id", "kind", "track_id", "title", "soundtrack", "duration_s", "file_path",
           "paired_with", "similarity", "decision", "note")  # fmt: skip


@dataclass(frozen=True)
class Flag:
    kind: str
    track_ids: tuple[int, ...]
    similarity: float | None  # the higher of the MERT and CLAP cosines, for pairs


def _pairs(track_ids: list[int], vectors: np.ndarray, threshold: float) -> dict:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = v @ v.T
    rows, cols = np.where(np.triu(sims, 1) >= threshold)
    return {(track_ids[a], track_ids[b]): float(sims[a, b]) for a, b in zip(rows, cols)}


def find_flags(
    durations: dict[int, float], models: dict[str, tuple[list[int], np.ndarray]]
) -> list[Flag]:
    """Flags for every pair above a model's threshold, then every short track."""
    best: dict[tuple[int, int], float] = {}
    for name, (ids, vectors) in models.items():
        for pair, sim in _pairs(ids, vectors, NEAR[name]).items():
            key = tuple(sorted(pair))
            best[key] = max(best.get(key, 0.0), sim)
    pairs = sorted(best.items(), key=lambda kv: -kv[1])
    flags = [Flag("identical audio" if s >= IDENTICAL else "near duplicate", p, s)
             for p, s in pairs]  # fmt: skip
    short = sorted((d, t) for t, d in durations.items() if d < FRAGMENT_SECONDS)
    flags += [Flag("short fragment", (t,), None) for _, t in short]
    return flags


def write_sheet(conn: sqlite3.Connection, flags: list[Flag], path: Path) -> bool:
    """Write the blank sheet. Never overwrites one that already exists."""
    if path.exists():
        return False
    info = {r["track_id"]: r for r in conn.execute(
        "SELECT track_id, title, soundtrack, duration_seconds, file_path FROM tracks")}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for number, flag in enumerate(flags, start=1):
            for tid in flag.track_ids:
                other = [t for t in flag.track_ids if t != tid]
                row = info[tid]
                writer.writerow([
                    number, flag.kind, tid, row["title"], row["soundtrack"] or "",
                    f"{row['duration_seconds']:.0f}", row["file_path"],
                    "; ".join(f"{t} {info[t]['title']}" for t in other),
                    "" if flag.similarity is None else f"{flag.similarity:.4f}", "", "",
                ])  # fmt: skip
    return True


@dataclass
class Review:
    decided: dict[int, str]  # track_id -> keep / remove
    rows: int
    undecided: int
    problems: list[str]
    warnings: list[str]

    def counts(self) -> Counter:
        return Counter(self.decided.values())


def read_sheet(path: Path) -> Review:
    decided: dict[int, str] = {}
    by_flag: dict[str, list[tuple[int, str]]] = {}
    problems: list[str] = []
    warnings: list[str] = []
    rows = undecided = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            rows += 1
            tid = int(row["track_id"])
            decision = (row.get("decision") or "").strip().lower()
            if not decision:
                undecided += 1
                continue
            if decision not in DECISIONS:
                problems.append(f"row {line} (track {tid}): decision '{decision}' "
                                "should be keep or remove")  # fmt: skip
                continue
            if decided.get(tid, decision) != decision:
                problems.append(f"row {line} (track {tid}): marked both keep and remove")
            decided[tid] = decision
            by_flag.setdefault(row["flag_id"], []).append((tid, decision))
    for flag_id, members in by_flag.items():
        if len(members) == 2 and all(d == "remove" for _, d in members):
            warnings.append(f"flag {flag_id}: both tracks of the pair are marked remove; "
                            "keep one unless both should go")  # fmt: skip
    return Review(decided, rows, undecided, problems, warnings)


def removed_paths(path: Path) -> frozenset[str]:
    """Library-relative paths of every track marked remove (empty if no sheet)."""
    if not path.exists():
        return frozenset()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return frozenset(r["file_path"] for r in csv.DictReader(handle)
                         if (r.get("decision") or "").strip().lower() == "remove")  # fmt: skip


def apply(conn: sqlite3.Connection, paths: frozenset[str]) -> list[sqlite3.Row]:
    """Delete the removed tracks; their features, clusters, evidence and
    enrichment go with them (ON DELETE CASCADE). Returns the deleted rows."""
    rows = [r for r in conn.execute(
        "SELECT track_id, file_path, title, soundtrack, duration_seconds FROM tracks")
        if r["file_path"] in paths]  # fmt: skip
    with conn:
        conn.executemany("DELETE FROM tracks WHERE track_id = ?", [(r["track_id"],) for r in rows])
    return rows
