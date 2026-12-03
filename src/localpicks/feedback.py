"""Request and rating logs, kept in the rec_log and ratings tables.

Every list of picks shown is logged with its ranked ids, each pick's component
scores, the weights used and the latency, so evaluation can replay it later.
Ratings point back at the request they were given in.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from localpicks.hybrid import Recommendation
from localpicks.preference import Listen, Rating


def log_request(conn: sqlite3.Connection, rec: Recommendation, query: str | None = None) -> int:
    """Store one recommendation request and return its request_id."""
    details = {
        "weights": {c: round(w, 4) for c, w in rec.weights.items()},
        "ratings_used": rec.ratings_used,
        "picks": [
            {"track_id": p.track_id, "score": round(p.score, 4), "match": round(p.match, 4),
             "taste": round(p.taste, 4),
             "components": {c: round(v, 4) for c, v in p.components.items()}}
            for p in rec.picks
        ],
    }
    with conn:
        cursor = conn.execute(
            "INSERT INTO rec_log (seed_track_id, query, ranked_track_ids, component_scores,"
            " latency_ms) VALUES (?, ?, ?, ?, ?)",
            (rec.seed_id, query, json.dumps([p.track_id for p in rec.picks]),
             json.dumps(details), round(rec.latency_ms, 2)),
        )
    return int(cursor.lastrowid)


def record_rating(
    conn: sqlite3.Connection,
    track_id: int,
    stars: int,
    request_id: int | None = None,
    seed_track_id: int | None = None,
    query: str | None = None,
) -> tuple[int, bool]:
    """Save a rating; returns (rating_id, is_new).

    Changing the stars of a pick within the same request updates that rating
    rather than adding another, so a correction does not count twice.
    """
    if not 1 <= int(stars) <= 5:
        raise ValueError(f"Stars must be 1 to 5, not {stars}.")
    with conn:
        if request_id is not None:
            row = conn.execute(
                "SELECT rating_id FROM ratings WHERE request_id = ? AND track_id = ?",
                (request_id, track_id),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE ratings SET stars = ?,"
                    " rated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE rating_id = ?",
                    (int(stars), row["rating_id"]),
                )
                return int(row["rating_id"]), False
        cursor = conn.execute(
            "INSERT INTO ratings (track_id, request_id, seed_track_id, query, stars)"
            " VALUES (?, ?, ?, ?, ?)",
            (track_id, request_id, seed_track_id, query, int(stars)),
        )
    return int(cursor.lastrowid), True


def update_rating(conn: sqlite3.Connection, rating_id: int, stars: int) -> None:
    """Change the stars of one rating (a correction, not a new rating)."""
    if not 1 <= int(stars) <= 5:
        raise ValueError(f"Stars must be 1 to 5, not {stars}.")
    with conn:
        conn.execute(
            "UPDATE ratings SET stars = ?, rated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
            " WHERE rating_id = ?", (int(stars), rating_id))


def load_ratings(conn: sqlite3.Connection) -> list[Rating]:
    """Every rating, oldest first."""
    return [
        Rating(row["track_id"], row["seed_track_id"], row["stars"], row["request_id"],
               row["rated_at"])
        for row in conn.execute(
            "SELECT track_id, seed_track_id, stars, request_id, rated_at FROM ratings"
            " ORDER BY rating_id"
        )
    ]


def log_listen(
    conn: sqlite3.Connection,
    track_id: int,
    seconds_heard: float,
    clip_seconds: float,
    skipped: bool,
    source: str,
    request_id: int | None = None,
    seed_track_id: int | None = None,
) -> int:
    """Store one clip play and return its listen_id."""
    heard = min(max(float(seconds_heard), 0.0), float(clip_seconds))
    with conn:
        cursor = conn.execute(
            "INSERT INTO listens (track_id, request_id, seed_track_id, source, seconds_heard,"
            " clip_seconds, skipped) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (track_id, request_id, seed_track_id, source, round(heard, 2),
             float(clip_seconds), int(bool(skipped))),
        )
    return int(cursor.lastrowid)


def load_listens(conn: sqlite3.Connection) -> list[Listen]:
    """Every clip play, oldest first."""
    return [
        Listen(row["track_id"], row["seed_track_id"], row["seconds_heard"],
               row["clip_seconds"], bool(row["skipped"]), row["listened_at"])
        for row in conn.execute(
            "SELECT track_id, seed_track_id, seconds_heard, clip_seconds, skipped, listened_at"
            " FROM listens ORDER BY listen_id"
        )
    ]


def request_ratings(conn: sqlite3.Connection, request_id: int) -> dict[int, int]:
    """Stars given to picks of one request, by track_id."""
    return {
        row["track_id"]: row["stars"]
        for row in conn.execute(
            "SELECT track_id, stars FROM ratings WHERE request_id = ?", (request_id,)
        )
    }


def export_logs(conn: sqlite3.Connection, exports_dir: Path) -> dict[str, int]:
    """Write rec_log.csv, ratings.csv and listens.csv; returns the row count of each."""
    exports_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    queries = {
        "rec_log.csv": (
            "SELECT r.request_id, r.created_at, r.seed_track_id, t.title AS seed_title, r.query,"
            " r.latency_ms, r.ranked_track_ids, r.component_scores"
            " FROM rec_log r LEFT JOIN tracks t ON t.track_id = r.seed_track_id"
            " ORDER BY r.request_id"
        ),
        "ratings.csv": (
            "SELECT g.rating_id, g.rated_at, g.request_id, g.seed_track_id, s.title AS seed_title,"
            " g.track_id, t.title, g.stars FROM ratings g"
            " LEFT JOIN tracks t ON t.track_id = g.track_id"
            " LEFT JOIN tracks s ON s.track_id = g.seed_track_id ORDER BY g.rating_id"
        ),
        "listens.csv": (
            "SELECT l.listen_id, l.listened_at, l.source, l.request_id, l.seed_track_id,"
            " l.track_id, t.title, l.seconds_heard, l.clip_seconds, l.skipped"
            " FROM listens l LEFT JOIN tracks t ON t.track_id = l.track_id ORDER BY l.listen_id"
        ),
    }
    for name, sql in queries.items():
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        with (exports_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows([tuple(row) for row in rows])
        counts[name] = len(rows)
    return counts
