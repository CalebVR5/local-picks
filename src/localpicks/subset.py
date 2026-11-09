"""Pick a reproducible development subset of the library."""

from __future__ import annotations

import csv
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

DEFAULT_SEED = 565
# One heavily repeated title, such as Rainbow Road, must not dominate the subset.
MAX_PER_GROUP = 6
# Share of the subset reserved for tracks whose title repeats, for the same-song test.
REPEATED_SHARE = 0.5


def title_key(title: str) -> str:
    """Normalize a title so versions of one song compare equal.

    This is a first pass: it also merges unrelated songs that share a generic
    name such as "Battle!". The title groups are cleaned by hand later.
    """
    without_notes = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", title).lower()
    return re.sub(r"\W+", " ", without_notes).strip()


def select_subset(
    tracks: list[sqlite3.Row] | list[dict],
    size: int,
    seed: int = DEFAULT_SEED,
) -> list:
    """Choose `size` tracks, half from repeated titles, the rest by soundtrack."""
    if size >= len(tracks):
        return sorted(tracks, key=lambda track: track["track_id"])

    rng = random.Random(seed)
    groups: dict[str, list] = defaultdict(list)
    for track in sorted(tracks, key=lambda item: item["track_id"]):
        groups[title_key(track["title"])].append(track)

    chosen = _pick_repeated(groups, int(size * REPEATED_SHARE), rng)
    chosen_ids = {track["track_id"] for track in chosen}
    remaining = [track for track in tracks if track["track_id"] not in chosen_ids]
    chosen += _fill_by_soundtrack(tracks, chosen, remaining, size - len(chosen), rng)
    return sorted(chosen, key=lambda track: track["track_id"])


def write_subset_csv(subset: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "file_path", "title", "soundtrack", "title_key"])
        for track in subset:
            writer.writerow(
                [
                    track["track_id"],
                    track["file_path"],
                    track["title"],
                    track["soundtrack"],
                    title_key(track["title"]),
                ]
            )


def _pick_repeated(groups: dict[str, list], budget: int, rng: random.Random) -> list:
    repeated = [members for members in groups.values() if len(members) > 1]
    rng.shuffle(repeated)
    # Groups spanning both soundtracks are the hardest same-song cases, so go first.
    repeated.sort(key=lambda members: len({m["soundtrack"] for m in members}) < 2)

    picked: list = []
    for members in repeated:
        room = budget - len(picked)
        if room < 2:
            break
        count = min(len(members), MAX_PER_GROUP, room)
        picked += rng.sample(members, count)
    return picked


def _fill_by_soundtrack(all_tracks, chosen, remaining, count, rng) -> list:
    """Top up so the whole subset roughly matches each soundtrack's share."""
    shuffled = list(remaining)
    rng.shuffle(shuffled)
    target_size = len(chosen) + count
    totals: dict[str | None, int] = defaultdict(int)
    for track in all_tracks:
        totals[track["soundtrack"]] += 1

    have: dict[str | None, int] = defaultdict(int)
    for track in chosen:
        have[track["soundtrack"]] += 1

    picked: list = []
    leftovers: list = []
    for track in shuffled:
        soundtrack = track["soundtrack"]
        quota = round(target_size * totals[soundtrack] / len(all_tracks))
        if have[soundtrack] < quota and len(picked) < count:
            picked.append(track)
            have[soundtrack] += 1
        else:
            leftovers.append(track)
    return picked + leftovers[: count - len(picked)]
