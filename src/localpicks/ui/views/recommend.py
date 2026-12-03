"""Recommend page: pick a seed song, get ten ranked picks, rate them.

Each list is ranked by the hybrid recommender and logged in rec_log. Ratings
are saved to the ratings table at once, and every REFIT_EVERY ratings the
preference model refits; the next list uses it.
"""

from __future__ import annotations

import random
from html import escape

import streamlit as st

from localpicks.preference import REFIT_EVERY
from localpicks.ui import components as ui, data, nav


def _seed_card(seed: dict, n_ratings: int) -> str:
    color = data.cluster_color(seed["cluster_id"])
    left = REFIT_EVERY - n_ratings % REFIT_EVERY
    chips = "".join([
        ui.chip(seed["cluster_name"], color),
        ui.chip(f'{seed["bpm"]:.0f} BPM', soft=True),
        ui.chip(f'{seed["musical_key"]} {seed["mode"]}', soft=True),
        *(ui.chip(m, soft=True) for m in seed["moods"]),
    ])
    return (
        f'<div class="lp-seed"><div class="lp-record" style="--label:{color}"></div>'
        f'<div class="grow"><h3>{escape(seed["title"])}</h3>'
        f'<p>{escape(data.byline(seed))}, {escape(data.soundtrack_short(seed["soundtrack"]))}</p>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap">{chips}</div></div>'
        f'<div class="lp-refit" style="--p:{(n_ratings % REFIT_EVERY) / REFIT_EVERY}" role="status">'
        '<svg viewBox="0 0 68 68" aria-hidden="true"><circle class="t" cx="34" cy="34" r="28"/>'
        '<circle class="p" cx="34" cy="34" r="28"/></svg>'
        f'<div><b>{left} more rating{"s" if left != 1 else ""}</b>'
        f"<span>until the ranker refits. {n_ratings} rated so far.</span></div></div></div>"
    )


def _weights(result: dict) -> str:
    """How the list was scored: each component's weight now against its starting weight."""
    model = data.preferences()
    rows = ""
    for i, w in enumerate(data.weight_table(model)):
        delta = w["now"] - w["prior"]
        change = (f'<em class="{"up" if delta > 0 else "down"}">{delta:+.0%}</em>'
                  if abs(delta) >= 0.005 else "<em></em>")
        rows += (f'<div class="lp-bar" style="--i:{i}"><span>{escape(w["component"])}</span>'
                 f'<div class="pair"><div class="ln"><i style="--v:{w["now"]:.3f}"></i>'
                 f'<b>{w["now"]:.0%}</b></div></div>{change}</div>')
    used = result["ratings_used"]
    note = (f"Weights learned from your first {used} ratings, blended with the starting weights."
            if used else f"Starting weights. They begin to adapt after {REFIT_EVERY} ratings.")
    return (f'<div class="lp-card lp-weights"><h3>How this list was ranked</h3><p>{note} '
            f'Ranked in {result["latency_ms"]:.0f} ms.</p><div class="lp-bars">{rows}</div></div>')


def _on_seed_change() -> None:
    ss = st.session_state
    if ss.seed_id is None:
        ss.rec_request = None
    else:
        nav.start_recommendation(ss.seed_id)


def _surprise(ids: list[int]) -> None:
    nav.start_recommendation(random.choice(ids))


def _gallery() -> str:
    """One central track from every cluster, as places to start."""
    cards = ""
    for i, c in enumerate(c for c in data.cluster_summary() if c["cluster_id"] >= 0):
        t = data.track(c["centre_track"])
        cards += (f'<button type="button" class="lp-sug" data-act="seed" data-id="{t["track_id"]}" '
                  f'style="--c:{c["color"]};--i:{i}">{ui.cover(t["track_id"], c["color"])}'
                  f'<span class="tx"><b>{escape(t["title"])}</b><span>{escape(data.byline(t))}</span>'
                  f'<em>{escape(c["name"])}, {t["bpm"]:.0f} BPM</em></span></button>')
    return f'<div class="lp-gallery">{cards}</div>'


def _result(req: dict) -> dict:
    """The ranked, logged list for this request; computed once, not on every rerun."""
    ss = st.session_state
    cached = ss.get("rec_result")
    if not cached or cached["local_id"] != req["id"]:
        cached = {"local_id": req["id"], **data.recommend(req["seed"])}
        ss.rec_result = cached
    return cached


def render() -> None:
    ss = st.session_state
    ss.setdefault("rec_request", None)  # {"id": int, "seed": track_id}
    pending = ss.pop("rec_pending_seed", None)
    if pending is not None:
        nav.start_recommendation(pending)
    toast = ss.pop("rec_toast", None)
    if toast:
        st.toast(toast, icon=":material/model_training:")

    n = len(data.ratings())
    ui.page_head("Recommend", "Choose a song you like to get ten more from your library, "
                 "each with the reasons it was picked.",
                 facts=[(n, "songs rated"), (n // REFIT_EVERY, "ranker refits")])

    ids = [t["track_id"] for t in sorted(data.tracks(), key=lambda t: t["title"])]
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.selectbox(
        "Seed song", ids, index=None, key="seed_id", placeholder="Type to search your library",
        on_change=_on_seed_change,
        format_func=lambda i: f'{data.track(i)["title"]}  ({data.byline(data.track(i))})')
    c2.button("Surprise me", on_click=_surprise, args=(ids,), width="stretch",
              icon=":material/shuffle:", help="Start from a random song")

    req = ss.rec_request
    if not req:
        ui.heading("Start from a song", "Search above, or pick one of these. There is one from "
                   "each kind of sound in your library.")
        act = ui.interactive(_gallery(), key="gallery")
        if act:
            ss.rec_pending_seed = int(act["id"])
            st.rerun()
        return

    result = _result(req)
    seed = data.track(req["seed"])
    summary = st.container()
    ui.heading("Ten picks", "The percentage is how closely a pick matches your seed. Rate each one "
               "from 1 to 5 stars to teach the ranker your taste.")
    rated, more = ui.picks(key="picks", request=req["id"], items=result["items"],
                           ratings=data.seed_ratings(req["seed"]))

    if more and more.get("request") == req["id"]:
        ss.rec_pending_seed = int(more["track_id"])
        st.rerun()
    if rated and rated.get("request") == req["id"]:
        stamp = (req["id"], int(rated["track_id"]), int(rated["stars"]))
        if ss.get("rec_last_rating") != stamp:  # the component repeats its last event on reruns
            ss.rec_last_rating = stamp
            total, refit = data.rate(int(rated["track_id"]), int(rated["stars"]),
                                     result["request_id"], req["seed"])
            if refit:
                ss.rec_toast = (f"{total} ratings in. The ranker refit on them, "
                                "and your next list uses it.")
            if total != n:  # redraw so the counts include this rating
                st.rerun()
    with summary:
        ui.raw(_seed_card(seed, n), key="seed_card")
    with st.expander("How this list was ranked"):
        ui.raw(_weights(result), key="rec_weights")
