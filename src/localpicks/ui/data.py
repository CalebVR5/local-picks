"""The real library, recommender and logs, shaped for the pages.

The library and its scoring matrices load once per server process. Ratings
and logs go straight to SQLite, so they survive restarts and are shared with
the CLI. Pages only call the functions here, never the database directly.
"""

from __future__ import annotations

import base64
import csv
import math
import random
from contextlib import closing
from functools import lru_cache

import numpy as np
import streamlit as st

from localpicks import feedback
from localpicks.clips import CLIP_SECONDS, ClipUnavailable, clip_window, ensure_clip
from localpicks.config import Config, load_config
from localpicks.db import connect, init_db
from localpicks.hybrid import COMPONENTS, PRIOR_WEIGHTS, HybridIndex
from localpicks.library import Library, Track, load_library
from localpicks.preference import (
    REFIT_EVERY,
    Listen,
    PreferenceModel,
    Rating,
    fit_preferences,
)

NEIGHBOURS = 6
_CLUSTER_PALETTE = ["#ef6f52", "#f2a53c", "#c5d86d", "#a995f0", "#6fb7e8",
                    "#4fcdc0", "#ec8fbd", "#8fc7a0", "#e8c35a", "#7f9cf5"]
_SOUNDTRACK_PALETTE = ["#f2a53c", "#6fb7e8", "#8fc7a0", "#ec8fbd"]
_SHORT_NAMES = {"Super Smash Bros. Anthology": "Smash Anthology"}
COMPONENT_LABELS = {
    "clap": "CLAP audio", "mert": "MERT audio", "tags": "Shared tags", "texture": "Texture",
    "tempo": "Tempo", "key": "Key", "cluster": "Same cluster",
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading your library")
def _engine() -> tuple[Config, Library, HybridIndex]:
    config = load_config()
    with closing(connect(config.db_path)) as conn:
        init_db(conn)
        library = load_library(conn, config.cache_dir, _listener_names(config))
    return config, library, HybridIndex(library)


def _listener_names(config: Config) -> dict[int, str]:
    """Cluster names a listener gave in the listening test, where there are any.

    They describe the clusters better than the tag-based auto-names.
    """
    path = config.exports_dir / "cluster_listening_score.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {int(row["cluster_id"]): row["listener_name"].strip().capitalize()
                for row in csv.DictReader(handle) if row.get("listener_name", "").strip()}


def _conn():
    conn = connect(_engine()[0].db_path)
    return closing(conn)


def library() -> Library:
    return _engine()[1]


def index() -> HybridIndex:
    return _engine()[2]


def config() -> Config:
    return _engine()[0]


# --------------------------------------------------------------------------
# Names and colours
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def soundtracks() -> list[str]:
    counts: dict[str, int] = {}
    for t in library().tracks:
        if t.soundtrack:
            counts[t.soundtrack] = counts.get(t.soundtrack, 0) + 1
    return sorted(counts, key=lambda s: -counts[s])


def soundtrack_short(name: str | None) -> str:
    if not name:
        return "Unknown soundtrack"
    return _SHORT_NAMES.get(name, name.split(":")[0].strip())


def soundtrack_color(name: str | None) -> str:
    names = soundtracks()
    return _SOUNDTRACK_PALETTE[names.index(name) % len(_SOUNDTRACK_PALETTE)] if name in names \
        else "#6c8482"


def cluster_name(cluster_id: int) -> str:
    return library().cluster_names.get(cluster_id, "Unclustered")


def cluster_color(cluster_id: int) -> str:
    return _CLUSTER_PALETTE[cluster_id % len(_CLUSTER_PALETTE)] if cluster_id >= 0 else "#6c8482"


def byline(t: dict) -> str:
    """Composer and source, skipping whichever the file tags leave out."""
    parts = [t["composer"], t["source_label"]]
    return ", ".join(p for p in parts if p) or soundtrack_short(t["soundtrack"])


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------


def _as_dict(t: Track) -> dict:
    return {
        "track_id": t.track_id, "title": t.title, "title_group": t.title_group,
        "composer": t.composer or "", "soundtrack": t.soundtrack or "",
        "source_label": t.source_label or "", "year": t.year,
        "duration_seconds": t.duration_seconds, "bpm": t.bpm or 0.0,
        "musical_key": t.musical_key or "", "mode": t.mode or "",
        "energy": t.energy or "", "style": (t.style or "").capitalize(),
        "moods": t.moods[:3], "instrumentation": t.instrumentation,
        "description": t.description or "",
        "cluster_id": t.cluster_id, "cluster_name": cluster_name(t.cluster_id),
        "umap_x": t.umap_x, "umap_y": t.umap_y,
    }


@lru_cache(maxsize=1)
def tracks() -> list[dict]:
    return [_as_dict(t) for t in library().tracks]


@lru_cache(maxsize=1)
def _by_id() -> dict[int, dict]:
    return {t["track_id"]: t for t in tracks()}


def track(track_id: int) -> dict:
    return _by_id()[track_id]


@lru_cache(maxsize=1)
def library_stats() -> dict:
    ts = tracks()
    return {
        "tracks": len(ts),
        "hours": sum(t["duration_seconds"] for t in ts) / 3600,
        "soundtracks": len({t["soundtrack"] for t in ts if t["soundtrack"]}),
        "clusters": len({t["cluster_id"] for t in ts if t["cluster_id"] >= 0}),
    }


@lru_cache(maxsize=1)
def cluster_summary() -> list[dict]:
    """One entry per cluster: size, average tempo and its most central track."""
    lib = library()
    out = []
    for cid in sorted(lib.cluster_names, key=lambda c: (c < 0, c)):
        rows = [i for i, t in enumerate(lib.tracks) if t.cluster_id == cid]
        if not rows:
            continue
        centroid = lib.clap[rows].mean(axis=0)
        centre = rows[int(np.argmax(lib.clap[rows] @ centroid))]
        bpms = [lib.tracks[i].bpm for i in rows if lib.tracks[i].bpm]
        out.append({"cluster_id": cid, "name": cluster_name(cid), "color": cluster_color(cid),
                    "count": len(rows), "bpm": sum(bpms) / len(bpms) if bpms else 0.0,
                    "centre_track": lib.tracks[centre].track_id})
    return out


@lru_cache(maxsize=1)
def filter_options() -> dict[str, list[str]]:
    ts = tracks()
    return {
        "cluster": [c["name"] for c in cluster_summary()],
        "style": sorted({t["style"] for t in ts if t["style"]}),
        "mood": sorted({m for t in ts for m in t["moods"]}),
        "soundtrack": soundtracks(),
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


@lru_cache(maxsize=1)
def _neighbour_table() -> dict[int, tuple[tuple[int, float], ...]]:
    """Each track's nearest tracks by CLAP cosine, versions of the same song left out."""
    lib = library()
    sims = lib.clap @ lib.clap.T
    groups = index().title_groups
    sims[groups[:, None] == groups[None, :]] = -np.inf
    top = np.argsort(-sims, axis=1)[:, :NEIGHBOURS]
    return {
        t.track_id: tuple((lib.tracks[j].track_id, round(float(max(sims[i, j], 0.0)), 3))
                          for j in top[i])
        for i, t in enumerate(lib.tracks)
    }


def neighbours(track_id: int) -> tuple[tuple[int, float], ...]:
    """Nearest tracks as (track_id, cosine similarity) pairs."""
    return _neighbour_table()[track_id]


def scan_file_names() -> list[str]:
    return [t["title"] for t in tracks()[:60]]


# --------------------------------------------------------------------------
# Recommending, rating and the preference model
# --------------------------------------------------------------------------


def ratings() -> list[Rating]:
    with _conn() as conn:
        return feedback.load_ratings(conn)


def listens() -> list[Listen]:
    with _conn() as conn:
        return feedback.load_listens(conn)


@lru_cache(maxsize=8)
def _fit(block: tuple[Rating, ...], heard: tuple[Listen, ...]) -> PreferenceModel | None:
    return fit_preferences(index(), list(block), list(heard))


def preferences(all_ratings: list[Rating] | None = None) -> PreferenceModel | None:
    """The model refit on the last whole block of REFIT_EVERY ratings, plus weak listens.

    Only listens from before the block's last rating are passed in, so the
    cached model stays the same until the next block completes.
    """
    rs = ratings() if all_ratings is None else all_ratings
    block = tuple(rs[: len(rs) // REFIT_EVERY * REFIT_EVERY])
    cutoff = block[-1].rated_at if block else None
    heard = tuple(item for item in listens()
                  if cutoff and item.signal and item.listened_at and item.listened_at <= cutoff)
    return _fit(block, heard)


def _waveform(track_id: int) -> list[float]:
    """Decorative bars for the preview control; not computed from the audio."""
    rng = random.Random(track_id)
    return [round(0.18 + 0.82 * abs(math.sin(j * 0.37 + track_id)) * rng.uniform(0.35, 1.0), 2)
            for j in range(56)]


def recommend(seed_id: int, count: int = 10, query: str | None = None,
              exclude: frozenset[int] = frozenset()) -> dict:
    """Rank picks for a seed, log the request and return it ready to show.

    `query` labels the request in rec_log (radio lists are logged as "radio").
    """
    model = preferences()
    rec = index().recommend(seed_id, count=count, preferences=model, exclude=exclude)
    with _conn() as conn:
        request_id = feedback.log_request(conn, rec, query=query)
    items = []
    for p in rec.picks:
        t = track(p.track_id)
        items.append({
            **{f: t[f] for f in ("track_id", "title", "composer", "soundtrack", "source_label",
                                 "cluster_id", "cluster_name", "bpm", "duration_seconds")},
            "byline": f"{byline(t)} in {soundtrack_short(t['soundtrack'])}",
            "soundtrack_short": soundtrack_short(t["soundtrack"]),
            "score": round(p.match, 3),
            "components": {c: round(v, 3) for c, v in p.components.items()},
            "taste": round(p.taste, 3),
            "reasons": p.reasons,
            "color": cluster_color(t["cluster_id"]),
            "waveform": _waveform(p.track_id),
            "preview_url": None,
        })
    return {"request_id": request_id, "seed": seed_id, "items": items,
            "weights": rec.weights, "ratings_used": rec.ratings_used,
            "latency_ms": rec.latency_ms}


def rate(track_id: int, stars: int, request_id: int | None, seed_id: int | None,
         rating_id: int | None = None) -> tuple[int, bool, int]:
    """Save a rating, or correct `rating_id` if given.

    Returns (ratings so far, whether this rating finished a refit block, rating_id).
    """
    with _conn() as conn:
        if rating_id is not None:
            feedback.update_rating(conn, rating_id, stars)
            is_new = False
        else:
            rating_id, is_new = feedback.record_rating(conn, track_id, stars, request_id, seed_id)
        total = conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
    return total, is_new and total % REFIT_EVERY == 0, rating_id


def seed_ratings(seed_id: int) -> dict[int, int]:
    """Latest stars given to each pick of this seed, over every request."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT track_id, stars FROM ratings WHERE seed_track_id = ? ORDER BY rating_id",
            (seed_id,),
        ).fetchall()
    return {row["track_id"]: row["stars"] for row in rows}


def weight_table(model: PreferenceModel | None) -> list[dict]:
    """Prior and current weight of each component, for the 'how it ranks' panel."""
    current = model.weights if model else PRIOR_WEIGHTS
    return [{"component": COMPONENT_LABELS[c], "prior": PRIOR_WEIGHTS[c], "now": current[c]}
            for c in COMPONENTS]


# --------------------------------------------------------------------------
# Listening
# --------------------------------------------------------------------------


@lru_cache(maxsize=24)
def _clip_uri(track_id: int) -> str:
    t = library().track(track_id)
    cfg = config()
    path = ensure_clip(cfg.library_path, cfg.cache_dir, t.file_path, t.file_hash,
                       t.duration_seconds)
    return "data:audio/mpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def clip(track_id: int) -> tuple[str | None, str | None]:
    """(data URI of the track's preview clip, None) or (None, why it cannot play)."""
    try:
        return _clip_uri(track_id), None
    except ClipUnavailable as exc:
        return None, str(exc)


def clip_seconds(track_id: int) -> float:
    return clip_window(track(track_id)["duration_seconds"], CLIP_SECONDS)[1]


def log_listen(track_id: int, seconds_heard: float, clip_len: float, skipped: bool,
               source: str, request_id: int | None = None, seed_id: int | None = None) -> None:
    with _conn() as conn:
        feedback.log_listen(conn, track_id, seconds_heard, clip_len, skipped, source,
                            request_id, seed_id)


def listen_count() -> int:
    with _conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM listens").fetchone()[0]


def track_stars(track_id: int, request_id: int | None, seed_id: int | None) -> int:
    """The stars already given to this track in this request (or for this seed), else 0."""
    with _conn() as conn:
        if request_id is not None:
            row = conn.execute("SELECT stars FROM ratings WHERE request_id = ? AND track_id = ?"
                               " ORDER BY rating_id DESC LIMIT 1", (request_id, track_id)).fetchone()
        else:
            row = conn.execute("SELECT stars FROM ratings WHERE track_id = ? AND seed_track_id IS ?"
                               " ORDER BY rating_id DESC LIMIT 1", (track_id, seed_id)).fetchone()
    return row["stars"] if row else 0
