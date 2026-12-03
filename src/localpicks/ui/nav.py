"""Moves between pages that carry a track along."""

from __future__ import annotations

import streamlit as st


def start_recommendation(track_id: int) -> None:
    """Make `track_id` the seed and ask for a fresh list of picks."""
    ss = st.session_state
    ss["seed_id"] = track_id
    ss["rec_request"] = {"id": (ss.get("rec_request") or {"id": 0})["id"] + 1, "seed": track_id}


def select_on_map(track_id: int | None) -> None:
    """Select a track on the map and show it in the map's search box."""
    ss = st.session_state
    ss["map_selected"] = track_id
    ss["map_rev"] = ss.get("map_rev", 0) + 1
    ss["map_pending_find"] = track_id


def go(page: str) -> None:
    st.switch_page(st.session_state["_pages"][page])


def new_entry(track_id: int, request_id: int | None = None, seed_id: int | None = None,
              reasons: list[dict] | None = None, radio: bool = False) -> dict:
    """One place in the Listen queue. `qid` tells repeated plays of a track apart."""
    ss = st.session_state
    ss["listen_qid"] = ss.get("listen_qid", 0) + 1
    return {"qid": ss["listen_qid"], "track_id": track_id, "request_id": request_id,
            "seed_id": seed_id, "reasons": reasons or [], "radio": radio,
            "status": None, "rating_id": None, "stars": 0}


def play_queue(entries: list[dict], start: int = 0) -> None:
    """Replace the Listen queue and start playing at `start`.

    Called from a click, so the browser lets the first clip play on its own.
    """
    ss = st.session_state
    ss["listen_queue"] = entries
    ss["listen_pos"] = start
    ss["listen_autoplay"] = True


def play_now(track_id: int) -> None:
    """Play one track; radio carries on from it when it ends."""
    play_queue([new_entry(track_id)])
