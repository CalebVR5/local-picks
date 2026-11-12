"""Recommend page: pick a seed song, get ten ranked picks, rate them."""

from __future__ import annotations

import random
from html import escape

import streamlit as st

from localpicks.ui import components as ui, nav, sample

REFIT_EVERY = 10


def _seed_card(seed: dict, n_ratings: int) -> str:
    color = sample.CLUSTER_COLORS[seed["cluster_id"]]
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
        f'<p>{escape(seed["composer"])}, {escape(sample.SOUNDTRACK_SHORT[seed["soundtrack"]])}</p>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap">{chips}</div></div>'
        f'<div class="lp-refit" style="--p:{(n_ratings % REFIT_EVERY) / REFIT_EVERY}" role="status">'
        '<svg viewBox="0 0 68 68" aria-hidden="true"><circle class="t" cx="34" cy="34" r="28"/>'
        '<circle class="p" cx="34" cy="34" r="28"/></svg>'
        f'<div><b>{left} more rating{"s" if left != 1 else ""}</b>'
        f"<span>until the ranker refits. {n_ratings} rated so far.</span></div></div></div>"
    )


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
    for i, c in enumerate(c for c in sample.cluster_summary() if c["cluster_id"] >= 0):
        t = sample.track(c["centre_track"])
        cards += (f'<button type="button" class="lp-sug" data-act="seed" data-id="{t["track_id"]}" '
                  f'style="--c:{c["color"]};--i:{i}">{ui.cover(t["track_id"], c["color"])}'
                  f'<span class="tx"><b>{escape(t["title"])}</b><span>{escape(t["composer"])}</span>'
                  f'<em>{escape(c["name"])}, {t["bpm"]:.0f} BPM</em></span></button>')
    return f'<div class="lp-gallery">{cards}</div>'


def render() -> None:
    ss = st.session_state
    ss.setdefault("ratings", {})        # (seed_id, track_id) -> stars
    ss.setdefault("rec_request", None)  # {"id": int, "seed": track_id}
    pending = ss.pop("rec_pending_seed", None)
    if pending is not None:
        nav.start_recommendation(pending)

    n = len(ss.ratings)
    ui.page_head("Recommend", "Choose a song you like to get ten more from your library, "
                 "each with the reasons it was picked.",
                 facts=[(n, "songs rated"), (n // REFIT_EVERY, "ranker refits")])

    ids = [t["track_id"] for t in sorted(sample.tracks(), key=lambda t: t["title"])]
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.selectbox(
        "Seed song", ids, index=None, key="seed_id", placeholder="Type to search your library",
        on_change=_on_seed_change,
        format_func=lambda i: f'{sample.track(i)["title"]}  ({sample.track(i)["composer"]})')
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

    seed = sample.track(req["seed"])
    summary = st.container()
    ui.heading("Ten picks", "The percentage is how closely a pick matches your seed. Rate each one "
               "from 1 to 5 stars to teach the ranker your taste.")
    items = [{**p, "soundtrack_short": sample.SOUNDTRACK_SHORT[p["soundtrack"]]}
             for p in sample.recommend(req["seed"])]
    seed_ratings = {tid: stars for (sid, tid), stars in ss.ratings.items() if sid == req["seed"]}
    rated, more = ui.picks(key="picks", request=req["id"], items=items, ratings=seed_ratings)

    if more and more.get("request") == req["id"]:
        ss.rec_pending_seed = int(more["track_id"])
        st.rerun()
    if rated and rated.get("request") == req["id"]:
        key = (req["seed"], int(rated["track_id"]))
        is_new = key not in ss.ratings
        ss.ratings[key] = int(rated["stars"])
        if is_new and len(ss.ratings) % REFIT_EVERY == 0:
            st.toast(f"{len(ss.ratings)} ratings in. The ranker refits here once it is connected.",
                     icon=":material/model_training:")
    with summary:
        ui.raw(_seed_card(seed, len(ss.ratings)), key="seed_card")
