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
