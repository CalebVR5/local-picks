"""Listen page: play 30-second clips through a queue, rate them, and keep going on radio.

Each clip played is logged in the listens table: the seconds heard, and
whether it was skipped. Skipping within the first 10 seconds is a weak "no"
and hearing the whole clip a weak "yes" for the preference model, kept apart
from star ratings. When the queue runs out, radio adds ten hybrid picks seeded
from the last track that was not skipped, leaving out everything already
queued, and logs them in rec_log as "radio".
"""

from __future__ import annotations

import random
from html import escape

import streamlit as st

from localpicks.preference import REFIT_EVERY
from localpicks.ui import components as ui, data, nav

HISTORY_SHOWN = 4
RADIO_COUNT = 10


def _queue() -> list[dict]:
    return st.session_state.setdefault("listen_queue", [])


def _radio_refill() -> None:
    """Append radio picks seeded from the last track that was not skipped."""
    ss = st.session_state
    queue = _queue()
    kept = [e for e in queue if e["status"] == "played"]
    seed = (kept or queue)[-1]["track_id"]
    result = data.recommend(seed, count=RADIO_COUNT, query="radio",
                            exclude=frozenset(e["track_id"] for e in queue))
    queue.extend(nav.new_entry(item["track_id"], result["request_id"], seed, item["reasons"],
                               radio=True) for item in result["items"])
    if not result["items"]:
        ss.listen_pos = len(queue) - 1


def _finish_current(heard: float, clip_len: float, skipped: bool) -> None:
    ss = st.session_state
    entry = _queue()[ss.listen_pos]
    entry["status"] = "skipped" if skipped else "played"
    data.log_listen(entry["track_id"], heard, clip_len, skipped, "listen",
                    entry["request_id"], entry["seed_id"])


def _advance(to: int | None = None) -> None:
    ss = st.session_state
    ss.listen_pos = ss.listen_pos + 1 if to is None else to
    ss.listen_autoplay = True
    if ss.listen_pos >= len(_queue()):
        _radio_refill()


def _handle(evt: dict) -> bool:
    """Apply a batch of player events. Returns True when the page must redraw."""
    ss = st.session_state
    if not evt or (evt.get("sid"), evt.get("n")) == ss.get("listen_evt_n"):
        return False
    ss.listen_evt_n = (evt.get("sid"), evt.get("n"))
    queue, redraw = _queue(), False
    for e in evt.get("events", []):
        if not queue or e.get("qid") != queue[ss.listen_pos]["qid"]:
            continue  # an event from a track that is no longer current
        entry = queue[ss.listen_pos]
        kind = e["type"]
        if kind == "started":
            ss.listen_autoplay = True
        elif kind in ("ended", "skip"):
            _finish_current(float(e["heard"]), float(e["clip_seconds"]), kind == "skip")
            _advance()
            redraw = True
        elif kind == "jump":
            target = next((i for i, q in enumerate(queue) if q["qid"] == e["target"]), None)
            if target is not None and target > ss.listen_pos:
                # Play it next: pull it forward, so the tracks it jumped stay queued.
                queue.insert(ss.listen_pos + 1, queue.pop(target))
                _finish_current(float(e["heard"]), float(e["clip_seconds"]), True)
                _advance()
                redraw = True
        elif kind == "rate":
            total, refit, entry["rating_id"] = data.rate(
                entry["track_id"], int(e["stars"]), entry["request_id"], entry["seed_id"],
                entry["rating_id"])
            entry["stars"] = int(e["stars"])
            if refit:
                ss.listen_toast = (f"{total} ratings in. The ranker refit on them, "
                                   "and radio uses it from the next list.")
            redraw = True
    return redraw


def _player_data(entry: dict) -> dict:
    ss = st.session_state
    queue = _queue()
    t = data.track(entry["track_id"])
    uri, error = data.clip(t["track_id"])
    kicker = ("Radio" if entry["radio"] else "From your list" if entry["request_id"]
              else "Now playing")
    chips = [t["cluster_name"], f'{t["bpm"]:.0f} BPM', f'{t["musical_key"]} {t["mode"]}', *t["moods"]]
    stars = entry["stars"] or data.track_stars(t["track_id"], entry["request_id"], entry["seed_id"])
    pos = ss.listen_pos
    shown = queue[max(0, pos - HISTORY_SHOWN):]
    rows = []
    for q in shown:
        qt = data.track(q["track_id"])
        i = queue.index(q)
        state = "current" if i == pos else ("next" if i > pos else (q["status"] or "played"))
        rows.append({"qid": q["qid"], "title": qt["title"], "byline": data.byline(qt),
                     "color": data.cluster_color(qt["cluster_id"]), "radio": q["radio"],
                     "state": state})
    return {
        "qid": entry["qid"], "clip": uri, "error": error, "autoplay": bool(ss.listen_autoplay),
        "clip_seconds": data.clip_seconds(t["track_id"]), "stars": stars, "queue": rows,
        "track": {"track_id": t["track_id"], "title": t["title"], "kicker": kicker,
                  "byline": f'{data.byline(t)}, {data.soundtrack_short(t["soundtrack"])}',
                  "color": data.cluster_color(t["cluster_id"]), "chips": chips,
                  "reasons": entry["reasons"], "description": t["description"]},
    }


def _start_from(track_id: int) -> None:
    nav.play_now(track_id)


def _picked() -> None:
    ss = st.session_state
    if ss.listen_pick is not None:
        _start_from(ss.listen_pick)
        ss.listen_pick = None


def _empty() -> None:
    ui.heading("Start listening", "Pick a song to play. Radio keeps going from there, or send "
               "a list here with Play all on the Recommend page, or Play in the Library or Map.")
    ids = [t["track_id"] for t in sorted(data.tracks(), key=lambda t: t["title"])]
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.selectbox("Play a song", ids, index=None, key="listen_pick", on_change=_picked,
                 placeholder="Type to search your library",
                 format_func=lambda i: f'{data.track(i)["title"]}  ({data.byline(data.track(i))})')
    c2.button("Surprise me", on_click=lambda: _start_from(random.choice(ids)), width="stretch",
              icon=":material/shuffle:", help="Start radio from a random song")


def render() -> None:
    ss = st.session_state
    ss.setdefault("listen_pos", 0)
    ss.setdefault("listen_autoplay", False)
    toast = ss.pop("listen_toast", None)
    if toast:
        st.toast(toast, icon=":material/model_training:")

    n_ratings = len(data.ratings())
    ui.page_head("Listen", "Thirty seconds from the middle of each track. Rate what you hear, "
                 "and skip what you don't: both teach the ranker.",
                 facts=[(data.listen_count(), "clips played"), (n_ratings, "songs rated"),
                        (n_ratings // REFIT_EVERY, "ranker refits")])

    queue = _queue()
    if not queue:
        _empty()
        return
    ss.listen_pos = min(ss.listen_pos, len(queue) - 1)

    evt = ui.player(key="player", data=_player_data(queue[ss.listen_pos]))
    if _handle(evt):
        st.rerun()

    # Cut the next clip now, so it starts at once when this one ends.
    if ss.listen_pos + 1 < len(queue):
        data.clip(queue[ss.listen_pos + 1]["track_id"])

    c1, c2, _ = st.columns([1, 1.5, 3.5])
    if c1.button("Clear queue", icon=":material/playlist_remove:", width="stretch"):
        ss.listen_queue, ss.listen_pos, ss.listen_autoplay = [], 0, False
        st.rerun()
    if c2.button("Recommend from this", icon=":material/auto_awesome:", width="stretch"):
        nav.start_recommendation(queue[ss.listen_pos]["track_id"])
        nav.go("recommend")
    st.html('<p class="lp-sub" style="margin-top:8px">Skipping in the first 10 seconds counts '
            "as a mild dislike and hearing a whole clip as a mild like, at a quarter of the "
            "weight of a star rating. Clips stay on this computer.</p>")
