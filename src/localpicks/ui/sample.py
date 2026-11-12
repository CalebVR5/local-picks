"""Sample data for the UI shell.

Everything the pages show comes through the functions in this module, so this
is the single place to swap in the real library, ranker and evaluation suite.
The shapes mirror the SQLite schema (tracks, audio_features, clusters,
enrichment) so the pages will not need to change when that happens.

Nothing here reads the database or the audio files. All values are invented.
"""

from __future__ import annotations

import csv
import io
import math
import random
from functools import lru_cache

IS_SAMPLE = True

SOUNDTRACKS = ["Mario Kart World: Unofficial Soundtrack", "Super Smash Bros. Anthology"]
SOUNDTRACK_SHORT = {SOUNDTRACKS[0]: "Mario Kart World", SOUNDTRACKS[1]: "Smash Anthology"}
SOUNDTRACK_COLORS = {SOUNDTRACKS[0]: "#f2a53c", SOUNDTRACKS[1]: "#6fb7e8"}
NOISE_COLOR = "#6c8482"

# id, name, colour, centre, style, bpm, energy, moods, instruments
_CLUSTERS = [
    (0, "Driving rock", "#ef6f52", (-5.2, 2.6), "Rock", 158, "high",
     ["driving", "tense", "triumphant"], ["electric guitar", "drums", "bass"]),
    (1, "Orchestral battle", "#f2a53c", (-1.6, 5.4), "Orchestral", 142, "high",
     ["epic", "tense", "heroic"], ["strings", "brass", "timpani"]),
    (2, "Chiptune", "#c5d86d", (4.9, 4.3), "Chiptune", 150, "medium",
     ["playful", "nostalgic", "bright"], ["square wave", "pulse bass", "noise drums"]),
    (3, "Jazz fusion", "#a995f0", (5.6, -0.8), "Jazz", 124, "medium",
     ["groovy", "relaxed", "playful"], ["saxophone", "electric piano", "slap bass"]),
    (4, "Calm piano", "#6fb7e8", (1.4, -5.2), "Ambient", 78, "low",
     ["calm", "wistful", "gentle"], ["piano", "soft strings", "harp"]),
    (5, "Tropical and latin", "#4fcdc0", (-4.4, -3.6), "Latin", 116, "medium",
     ["sunny", "relaxed", "festive"], ["steel drums", "acoustic guitar", "percussion"]),
    (6, "Electronic dance", "#ec8fbd", (0.6, 0.6), "Electronic", 134, "high",
     ["energetic", "driving", "bright"], ["synth lead", "drum machine", "synth bass"]),
    (7, "Eerie ambient", "#8fc7a0", (-7.6, -0.6), "Ambient", 92, "low",
     ["eerie", "mysterious", "tense"], ["pads", "choir", "bells"]),
]
CLUSTER_NAMES = {c[0]: c[1] for c in _CLUSTERS} | {-1: "Unclustered"}
CLUSTER_COLORS = {c[0]: c[2] for c in _CLUSTERS} | {-1: NOISE_COLOR}

_PLACES = ["Coastal", "Skyline", "Moonlit", "Crystal", "Thunder", "Desert", "Frozen", "Neon",
           "Harbour", "Canyon", "Orchard", "Starlit", "Volcano", "Meadow", "Lantern", "Cloudtop",
           "Boardwalk", "Glacier", "Temple", "Clockwork", "Sunset", "Emerald", "Rainy", "Golden"]
_THINGS = ["Circuit", "Highway", "Showdown", "Parade", "Ruins", "Rally", "Garden", "Fortress",
           "Arena", "Festival", "Speedway", "Lagoon", "Summit", "Gallery", "Crossing", "Workshop",
           "Marketplace", "Observatory", "Raceway", "Battlefield"]
_SUFFIX = ["", "", "", "", " (Final Lap)", " (Night)", " (Remix)", " (Brawl Arrangement)",
           " (Frontrunning)", " (Underwater)"]
_COMPOSERS = ["A. Ishida", "M. Kondou", "R. Nagamatsu", "S. Hokari", "Y. Tsukada", "K. Totani",
              "H. Sakurada", "T. Minegawa", "A. Asahina", "J. Ishikura"]
_SOURCES = {
    SOUNDTRACKS[0]: ["Grand Prix", "Free Roam", "Knockout Tour", "Battle Mode"],
    SOUNDTRACKS[1]: ["Racing", "Adventure", "Fighting", "Puzzle", "Platformer", "Role-playing"],
}
_KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

N_TRACKS = 340


@lru_cache(maxsize=1)
def tracks() -> list[dict]:
    """Every track in the working library, one dict per track."""
    rng = random.Random(565)
    used: set[str] = set()
    out: list[dict] = []
    for i in range(N_TRACKS):
        noise = rng.random() < 0.05
        c = rng.choice(_CLUSTERS)
        cid, cname, _, (cx, cy), style, bpm, energy, moods, instruments = c
        if noise:
            x, y = rng.uniform(-9, 8), rng.uniform(-7, 7.5)
        else:
            ang, rad = rng.uniform(0, math.tau), abs(rng.gauss(0, 1.0))
            x, y = cx + math.cos(ang) * rad * 1.35, cy + math.sin(ang) * rad * 1.05
        while True:
            title = f"{rng.choice(_PLACES)} {rng.choice(_THINGS)}{rng.choice(_SUFFIX)}"
            if title not in used:
                used.add(title)
                break
        soundtrack = SOUNDTRACKS[0] if rng.random() < 0.27 else SOUNDTRACKS[1]
        out.append({
            "track_id": i + 1,
            "title": title,
            "title_group": title.split(" (")[0],
            "composer": rng.choice(_COMPOSERS),
            "soundtrack": soundtrack,
            "source_label": rng.choice(_SOURCES[soundtrack]),
            "year": rng.randint(1992, 2025),
            "duration_seconds": rng.uniform(72, 318),
            "bpm": round(max(56.0, rng.gauss(bpm, 9)), 1),
            "musical_key": rng.choice(_KEYS),
            "mode": rng.choice(["major", "minor"]),
            "loudness": round(rng.uniform(-19, -7), 1),
            "energy": energy if rng.random() < 0.8 else rng.choice(["low", "medium", "high"]),
            "style": style,
            "moods": rng.sample(moods, 2),
            "instrumentation": rng.sample(instruments, 2),
            "cluster_id": -1 if noise else cid,
            "cluster_name": "Unclustered" if noise else cname,
            "umap_x": round(x, 3),
            "umap_y": round(y, 3),
        })
    return out


@lru_cache(maxsize=1)
def _by_id() -> dict[int, dict]:
    return {t["track_id"]: t for t in tracks()}


def track(track_id: int) -> dict:
    return _by_id()[track_id]


def library_stats() -> dict:
    ts = tracks()
    return {
        "tracks": len(ts),
        "hours": sum(t["duration_seconds"] for t in ts) / 3600,
        "soundtracks": len({t["soundtrack"] for t in ts}),
        "clusters": len({t["cluster_id"] for t in ts if t["cluster_id"] >= 0}),
    }


@lru_cache(maxsize=1)
def cluster_summary() -> list[dict]:
    """One entry per cluster: size, average tempo and its most central track."""
    out = []
    for cid in sorted(CLUSTER_NAMES, key=lambda c: (c < 0, c)):
        members = [t for t in tracks() if t["cluster_id"] == cid]
        if not members:
            continue
        cx = sum(t["umap_x"] for t in members) / len(members)
        cy = sum(t["umap_y"] for t in members) / len(members)
        centre = min(members, key=lambda t: math.hypot(t["umap_x"] - cx, t["umap_y"] - cy))
        out.append({"cluster_id": cid, "name": CLUSTER_NAMES[cid], "color": CLUSTER_COLORS[cid],
                    "count": len(members), "bpm": sum(t["bpm"] for t in members) / len(members),
                    "centre_track": centre["track_id"]})
    return out


def filter_options() -> dict[str, list[str]]:
    ts = tracks()
    return {
        "cluster": [c[1] for c in _CLUSTERS] + ["Unclustered"],
        "style": sorted({t["style"] for t in ts}),
        "mood": sorted({m for t in ts for m in t["moods"]}),
        "soundtrack": SOUNDTRACKS,
    }


def search(query: str = "", clusters=(), styles=(), moods=(), soundtracks=()) -> list[dict]:
    """Tracks matching the search text and every active filter."""
    q = query.strip().lower()
    out = []
    for t in tracks():
        if q and q not in f"{t['title']} {t['composer']} {t['source_label']}".lower():
            continue
        if clusters and t["cluster_name"] not in clusters:
            continue
        if styles and t["style"] not in styles:
            continue
        if moods and not set(moods) & set(t["moods"]):
            continue
        if soundtracks and t["soundtrack"] not in soundtracks:
            continue
        out.append(t)
    return out


def _dist(a: dict, b: dict) -> float:
    return math.hypot(a["umap_x"] - b["umap_x"], a["umap_y"] - b["umap_y"])


@lru_cache(maxsize=None)
def neighbours(track_id: int, k: int = 6) -> tuple[tuple[int, float], ...]:
    """Nearest tracks as (track_id, similarity 0-1) pairs."""
    seed = track(track_id)
    ranked = sorted((t for t in tracks() if t["track_id"] != track_id), key=lambda t: _dist(seed, t))
    return tuple((t["track_id"], round(1 / (1 + 0.55 * _dist(seed, t)), 3)) for t in ranked[:k])


def _reasons(seed: dict, pick: dict) -> list[dict]:
    reasons = []
    diff = abs(seed["bpm"] - pick["bpm"])
    if diff <= 14:
        reasons.append({
            "kind": "tempo", "label": "Similar tempo",
            "detail": f"{pick['bpm']:.0f} vs {seed['bpm']:.0f} BPM",
            "a": seed["bpm"], "b": pick["bpm"], "max": 200,
        })
    shared = [m for m in pick["moods"] if m in seed["moods"]]
    if shared:
        reasons.append({"kind": "mood", "label": "Shared mood", "detail": " and ".join(shared)})
    if seed["cluster_id"] == pick["cluster_id"] and seed["cluster_id"] >= 0:
        reasons.append({"kind": "cluster", "label": "Same cluster", "detail": pick["cluster_name"]})
    if seed["musical_key"] == pick["musical_key"] and seed["mode"] == pick["mode"]:
        reasons.append({"kind": "key", "label": "Same key",
                        "detail": f"{pick['musical_key']} {pick['mode']}"})
    elif seed["mode"] == pick["mode"]:
        reasons.append({"kind": "key", "label": "Same mode", "detail": pick["mode"]})
    inst = [m for m in pick["instrumentation"] if m in seed["instrumentation"]]
    if inst:
        reasons.append({"kind": "instrument", "label": "Shared instrument", "detail": inst[0]})
    if not reasons:
        reasons.append({"kind": "audio", "label": "Close in sound", "detail": "audio embedding"})
    return reasons[:3]


@lru_cache(maxsize=64)
def recommend(seed_id: int, k: int = 10) -> list[dict]:
    """Ranked picks for a seed track. Each pick carries its score and reasons."""
    seed = track(seed_id)
    rng = random.Random(seed_id)
    scored = []
    for t in tracks():
        if t["track_id"] == seed_id or t["title_group"] == seed["title_group"]:
            continue
        audio = 1 / (1 + 0.45 * _dist(seed, t))
        tempo = max(0.0, 1 - abs(seed["bpm"] - t["bpm"]) / 60)
        mood = len(set(seed["moods"]) & set(t["moods"])) / 2
        score = 0.62 * audio + 0.2 * tempo + 0.18 * mood
        scored.append((score, audio, tempo, mood, t))
    scored.sort(key=lambda s: -s[0])
    picks = []
    for score, audio, tempo, mood, t in scored[:k]:
        wave_rng = random.Random(t["track_id"])
        picks.append({
            **{f: t[f] for f in ("track_id", "title", "composer", "soundtrack", "source_label",
                                 "cluster_id", "cluster_name", "bpm", "duration_seconds")},
            "score": round(min(0.99, score + rng.uniform(0, 0.03)), 3),
            "components": {"audio": round(audio, 3), "tempo": round(tempo, 3), "mood": round(mood, 3)},
            "reasons": _reasons(seed, t),
            "color": CLUSTER_COLORS[t["cluster_id"]],
            "waveform": [round(0.18 + 0.82 * abs(math.sin(j * 0.37 + t["track_id"]))
                               * wave_rng.uniform(0.35, 1.0), 2) for j in range(56)],
            "preview_url": None,  # set to a served audio clip once the library is connected
        })
    return picks


SCAN_STAGES = [
    {"name": "Read tags", "note": "Titles, composers and soundtracks from each file", "weight": 1.0},
    {"name": "Decode audio", "note": "Converted to 48 kHz mono", "weight": 2.2},
    {"name": "Embed", "note": "Three 10-second windows per track", "weight": 3.0},
    {"name": "Measure features", "note": "Tempo, key, loudness and onsets", "weight": 1.6},
    {"name": "Cluster", "note": "Group tracks that sound alike", "weight": 0.9},
]

EVAL_STAGES = [
    {"name": "Same-song recall", "note": "Do versions of one song land together?", "weight": 1.2},
    {"name": "Baselines", "note": "Random, tags only and MFCC rankings", "weight": 1.6},
    {"name": "Precision@10", "note": "30 seed songs against hand judgments", "weight": 2.0},
    {"name": "nDCG@10", "note": "Rank-aware score on the same judgments", "weight": 2.0},
    {"name": "Learning curve", "note": "Replay the ratings log in order", "weight": 1.4},
]


def scan_file_names() -> list[str]:
    """A few file names for the scan ticker."""
    return [t["title"] + (".flac" if t["soundtrack"] == SOUNDTRACKS[0] else ".mp3")
            for t in tracks()[:60]]


def evaluation() -> dict:
    """Results of the evaluation suite. Invented numbers until it is connected."""
    methods = [
        {"method": "Random", "precision": 0.11, "ndcg": 0.09, "kind": "baseline"},
        {"method": "Tags only", "precision": 0.29, "ndcg": 0.26, "kind": "baseline"},
        {"method": "MFCC", "precision": 0.41, "ndcg": 0.38, "kind": "baseline"},
        {"method": "MERT", "precision": 0.58, "ndcg": 0.55, "kind": "model"},
        {"method": "CLAP", "precision": 0.63, "ndcg": 0.60, "kind": "model"},
        {"method": "Hybrid ranker", "precision": 0.74, "ndcg": 0.71, "kind": "ours"},
    ]
    by_k = [{"k": k, "hybrid": round(0.86 - 0.012 * k, 3), "clap": round(0.76 - 0.013 * k, 3),
             "mfcc": round(0.55 - 0.014 * k, 3)} for k in (1, 3, 5, 10, 15, 20)]
    curve = [{"ratings": n, "ndcg": round(0.60 + 0.115 * (1 - math.exp(-n / 70)), 3)}
             for n in range(0, 201, 10)]
    return {"methods": methods, "by_k": by_k, "learning_curve": curve,
            "seeds": 30, "ratings": 200, "seconds": 41.8}


def _csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def evaluation_exports() -> list[dict]:
    """Files the Evaluate page offers. PNG graphs have no data until connected."""
    ev = evaluation()
    return [
        {"file": "ranking_vs_baselines.csv", "about": "Precision@10 and nDCG@10 for every method",
         "data": _csv(ev["methods"]), "mime": "text/csv"},
        {"file": "precision_by_k.csv", "about": "Precision at k from 1 to 20",
         "data": _csv(ev["by_k"]), "mime": "text/csv"},
        {"file": "learning_curve.csv", "about": "nDCG@10 as ratings accumulate",
         "data": _csv(ev["learning_curve"]), "mime": "text/csv"},
        {"file": "ranking_vs_baselines.png", "about": "Bar graph of both metrics",
         "data": None, "mime": "image/png"},
        {"file": "learning_curve.png", "about": "Line graph of the learning curve",
         "data": None, "mime": "image/png"},
    ]
