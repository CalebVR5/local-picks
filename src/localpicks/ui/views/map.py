"""Map page: 2-D scatter of the library; click a point to see its neighbours."""

from __future__ import annotations

from html import escape

import streamlit as st

from localpicks.ui import components as ui, data, nav

_UNSET = object()


def _points() -> list[dict]:
    return [{
        "id": t["track_id"], "x": t["umap_x"], "y": t["umap_y"], "t": t["title"],
        "g": t["cluster_name"], "k": data.soundtrack_short(t["soundtrack"]),
        "c": data.cluster_color(t["cluster_id"]), "s": data.soundtrack_color(t["soundtrack"]),
        "n": [i for i, _ in data.neighbours(t["track_id"])],
    } for t in data.tracks()]


def _legend() -> dict:
    return {
        "cluster": [[c["name"], c["color"]] for c in data.cluster_summary()],
        "soundtrack": [[data.soundtrack_short(s), data.soundtrack_color(s)]
                       for s in data.soundtracks()],
    }


def _detail(t: dict) -> str:
    color = data.cluster_color(t["cluster_id"])
    rows = ""
    for i, (nid, sim) in enumerate(data.neighbours(t["track_id"])):
        n = data.track(nid)
        rows += (f'<button type="button" class="lp-nb" data-act="select" data-id="{nid}" '
                 f'style="--i:{i};--c:{data.cluster_color(n["cluster_id"])};--w:{sim}" '
                 f'aria-label="Select {escape(n["title"])}, similarity {sim:.2f}">'
                 f'<span class="nm"><b>{escape(n["title"])}</b><span class="sim"><i></i></span></span>'
                 f"<em>{sim:.2f}</em></button>")
    facts = [("Soundtrack", data.soundtrack_short(t["soundtrack"])), ("Tempo", f'{t["bpm"]:.0f} BPM'),
             ("Key", f'{t["musical_key"]} {t["mode"]}'), ("Length", ui.duration(t["duration_seconds"])),
             ("Style", t["style"] or "Not described"), ("Mood", ", ".join(t["moods"]) or "Not described")]
    facts_html = "".join(f"<div><span>{escape(k)}</span><b>{escape(v)}</b></div>" for k, v in facts)
    return (f'<div class="lp-detail"><button type="button" class="lp-x" data-act="clear" '
            f'aria-label="Clear selection" title="Clear selection"></button>'
            f'<div class="top">{ui.cover(t["track_id"], color)}'
            f'<div style="min-width:0"><h3>{escape(t["title"])}</h3><div class="by">{escape(data.byline(t))}</div></div></div>'
            f'<div style="margin-top:16px">{ui.chip(t["cluster_name"], color)}</div>'
            f'<div class="lp-facts">{facts_html}</div>'
            f'<h4>Nearest tracks</h4><p class="lp-sub" style="font-size:.84rem;margin:0 0 4px">'
            f"Click one to jump to it. The number is its CLAP similarity, from 0 to 1.</p>{rows}</div>")


def _clusters() -> str:
    """Shown while nothing is selected: every cluster, as a way into the map."""
    cs = data.cluster_summary()
    top = max(c["count"] for c in cs)
    rows = "".join(
        f'<button type="button" class="lp-cl" data-act="select" data-id="{c["centre_track"]}" '
        f'style="--c:{c["color"]};--w:{c["count"] / top:.3f};--i:{i}" '
        f'aria-label="Jump to {escape(c["name"])}, {c["count"]} tracks">'
        f'<span class="nm"><b>{escape(c["name"])}</b><span class="sim"><i></i></span></span>'
        f'<em>{c["count"]}</em></button>' for i, c in enumerate(cs))
    return ('<div class="lp-detail"><h3 style="padding:0">Clusters</h3>'
            '<p class="lp-sub" style="font-size:.88rem;margin:6px 0 10px">Click a dot on the map, '
            "or jump to the middle of a cluster. The number is how many tracks it holds.</p>"
            f"{rows}</div>")


def _from_search() -> None:
    ss = st.session_state
    ss.map_selected = ss.map_find
    ss.map_rev += 1


def render() -> None:
    ss = st.session_state
    ss.setdefault("map_selected", None)
    ss.setdefault("map_rev", 0)
    ss.setdefault("map_last_click", None)
    pending = ss.pop("map_pending_find", _UNSET)
    if pending is not _UNSET:
        ss.map_find = pending  # keep the search box in step with the map

    st_ = data.library_stats()
    ui.page_head("Map", "Each dot is a track, and tracks that sound alike sit close together. "
                 "Click a dot to see its nearest neighbours.",
                 facts=[(st_["tracks"], "tracks"), (st_["clusters"], "clusters")])

    c1, c2 = st.columns([1.2, 2], vertical_alignment="bottom")
    mode = c1.segmented_control("Colour by", ["Cluster", "Soundtrack"], default="Cluster",
                                key="map_mode") or "Cluster"
    ids = [t["track_id"] for t in sorted(data.tracks(), key=lambda t: t["title"])]
    c2.selectbox("Find a track", ids, index=None, key="map_find", on_change=_from_search,
                 placeholder="Type a title to jump to it",
                 format_func=lambda i: data.track(i)["title"])

    left, right = st.columns([2.3, 1], gap="medium")
    with left:
        click = ui.library_map(key="map", points=_points(), mode=mode.lower(), legend=_legend(),
                               selected=ss.map_selected, rev=ss.map_rev)
    if click and click.get("n") != ss.map_last_click:
        ss.map_last_click = click.get("n")
        ss.map_selected = click.get("id")
        ss.map_pending_find = click.get("id")
        st.rerun()

    with right:
        if ss.map_selected is None:
            act = ui.interactive(_clusters(), key="map_clusters")
            if act:
                nav.select_on_map(int(act["id"]))
                st.rerun()
            return
        act = ui.interactive(_detail(data.track(ss.map_selected)), key="map_detail")
        if act:
            nav.select_on_map(int(act["id"]) if act["act"] == "select" else None)
            st.rerun()
        b1, b2 = st.columns(2)
        if b1.button("Play", icon=":material/play_arrow:", width="stretch"):
            nav.play_now(ss.map_selected)
            nav.go("listen")
        if b2.button("Recommend from this", type="primary", width="stretch"):
            nav.start_recommendation(ss.map_selected)
            nav.go("recommend")
