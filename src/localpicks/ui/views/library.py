"""Library page: browse and filter tracks, and scan a folder."""

from __future__ import annotations

from html import escape

import streamlit as st

from localpicks.ui import components as ui, data, nav, sample

PAGE_SIZE = 25

# column id -> (header label, sort key or None, css class)
COLUMNS = {
    "title": ("Title", lambda t: t["title"].lower(), ""),
    "soundtrack": ("Soundtrack", lambda t: t["soundtrack"], "c-soundtrack"),
    "source": ("Source", lambda t: t["source_label"], "c-source"),
    "year": ("Year", lambda t: t["year"] or 0, "c-year num"),
    "cluster": ("Cluster", lambda t: t["cluster_name"], "c-cluster"),
    "mood": ("Mood", None, "c-mood"),
    "bpm": ("BPM", lambda t: t["bpm"], "c-bpm num"),
    "key": ("Key", lambda t: (t["musical_key"], t["mode"]), "c-key"),
    "length": ("Length", lambda t: t["duration_seconds"], "c-length num"),
}
# session keys of every filter and the value that means "not filtering"
FILTERS = {"lib_q": "", "lib_style": None, "lib_mood": None, "lib_st": None, "lib_cluster": []}


def _head(sort: tuple[str, bool]) -> str:
    cells = ""
    for col, (label, key, cls) in COLUMNS.items():
        if key is None:
            cells += f'<th scope="col" class="{cls}">{escape(label)}</th>'
            continue
        on = sort[0] == col
        state = ("descending" if sort[1] else "ascending") if on else "none"
        btn = "lp-sort" + (" on" if on else "") + (" desc" if on and sort[1] else "")
        cells += (f'<th scope="col" class="{cls}" aria-sort="{state}"><button type="button" '
                  f'class="{btn}" data-act="sort" data-id="{col}" '
                  f'title="Sort by {escape(label.lower())}">{escape(label)}</button></th>')
    return f'<thead><tr>{cells}<th scope="col" class="lp-acts"><span class="lp-faint">Actions</span></th></tr></thead>'


def _row(t: dict) -> str:
    color = data.cluster_color(t["cluster_id"])
    title, tid = escape(t["title"]), t["track_id"]
    return (
        f'<tr><td><div class="lp-song">{ui.cover(tid, color)}<div class="tx"><b title="{title}">{title}</b>'
        f'<span title="{escape(t["composer"])}">{escape(t["composer"] or data.soundtrack_short(t["soundtrack"]))}</span></div></div></td>'
        f'<td class="c-soundtrack">{escape(data.soundtrack_short(t["soundtrack"]))}</td>'
        f'<td class="c-source">{escape(t["source_label"])}</td>'
        f'<td class="c-year num">{t["year"] or ""}</td>'
        f'<td class="c-cluster"><span class="lp-dot" style="--c:{color}" title="{escape(t["cluster_name"])}">{escape(t["cluster_name"])}</span></td>'
        f'<td class="c-mood">{escape(", ".join(t["moods"]))}</td>'
        f'<td class="c-bpm num">{t["bpm"]:.0f}</td>'
        f'<td class="c-key">{escape(t["musical_key"])} {escape(t["mode"])}</td>'
        f'<td class="c-length num">{ui.duration(t["duration_seconds"])}</td>'
        f'<td class="lp-acts">'
        f'<button type="button" data-act="play" data-id="{tid}" aria-label="Play {title}" title="Play a 30-second clip on the Listen page">Play</button>'
        f'<button type="button" data-act="similar" data-id="{tid}" aria-label="Find tracks similar to {title}" title="Recommend songs like this one">Similar</button>'
        f'<button type="button" data-act="map" data-id="{tid}" aria-label="Show {title} on the map" title="Show this track on the map">Map</button>'
        f"</td></tr>"
    )


def _table(found: list[dict], sort: tuple[str, bool], page: int) -> str:
    pages = max(1, -(-len(found) // PAGE_SIZE))
    start = page * PAGE_SIZE
    shown = found[start:start + PAGE_SIZE]
    rows = "".join(_row(t) for t in shown)
    prev_off = " disabled" if page == 0 else ""
    next_off = " disabled" if page >= pages - 1 else ""
    return (
        f'<div class="lp-tablewrap"><table class="lp-table"><caption style="position:absolute;left:-9999px">'
        f"Tracks in your library</caption>{_head(sort)}<tbody>{rows}</tbody></table>"
        f'<div class="lp-tfoot"><span>{start + 1:,} to {start + len(shown):,} of {len(found):,} tracks</span>'
        f'<div class="lp-pager"><button type="button" data-act="page" data-id="prev"{prev_off}>Previous</button>'
        f"<span>Page {page + 1} of {pages}</span>"
        f'<button type="button" data-act="page" data-id="next"{next_off}>Next</button></div></div></div>'
    )


def _ribbon(active: list[str]) -> str:
    """Clusters drawn to scale. Each segment is a button that filters the list."""
    segs = ""
    for i, c in enumerate(data.cluster_summary()):
        on = c["name"] in active
        cls = "on" if on else ("off" if active else "")
        segs += (f'<button type="button" class="{cls}" data-act="cluster" data-id="{escape(c["name"])}" '
                 f'style="flex:{c["count"]};--c:{c["color"]};--i:{i}" aria-pressed="{str(on).lower()}" '
                 f'title="{escape(c["name"])}: {c["count"]} tracks">'
                 f'<b>{escape(c["name"])}</b><span>{c["count"]}</span></button>')
    return f'<div class="lp-mix" role="group" aria-label="Filter by cluster">{segs}</div>'


def _first_page() -> None:
    st.session_state["lib_page"] = 0


def _clear_filters() -> None:
    for key, empty in FILTERS.items():
        st.session_state[key] = [] if isinstance(empty, list) else empty
    _first_page()


def render() -> None:
    ss = st.session_state
    ss.setdefault("scan_run", 0)
    ss.setdefault("scan_completed", 0)
    ss.setdefault("lib_page", 0)
    ss.setdefault("lib_sort", ("title", False))
    ss.setdefault("lib_cluster", [])
    s = data.library_stats()

    ui.page_head("Library", "Search and filter your tracks, or scan a folder to add more.",
                 facts=[(s["tracks"], "tracks"), (s["hours"], "hours"),
                        (s["soundtracks"], "soundtracks"), (s["clusters"], "clusters")])

    # ---- music folder -----------------------------------------------------
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    folder = c1.text_input("Music folder", value=str(data.config().library_path or "~/Music"), placeholder="/Volumes/SSD/Music",
                           help="MP3, FLAC and WAV files in this folder and its subfolders are read.")
    scanning = ss.scan_run != ss.scan_completed
    if c2.button("Scanning" if scanning else "Scan folder", type="primary", width="stretch",
                 disabled=scanning):
        if folder.strip():
            ss.scan_run += 1
            st.rerun()
        else:
            st.error("Enter the path of your music folder, then scan again.")

    if ss.scan_run:  # the console only takes up space once a scan has been asked for
        finished = ui.pipeline(
            key="scan", run=ss.scan_run, completed=ss.scan_completed,
            stages=sample.SCAN_STAGES, total=s["tracks"],
            idle=("Ready", "Choose a folder and scan it"),
            running_text=f"Scanning {s['tracks']:,} tracks",
            done=(f"{s['tracks']:,} tracks", "Scan finished"),
            files=data.scan_file_names(),
        )
        if finished and ss.scan_completed != ss.scan_run:
            ss.scan_completed = ss.scan_run
            st.toast("Scan finished. This was a sample run, so no files were read.",
                     icon=":material/check_circle:")
            st.rerun()

    # ---- filters ----------------------------------------------------------
    ui.heading("Tracks")
    opts = data.filter_options()
    f = st.columns([2.4, 1, 1, 1.2])
    query = f[0].text_input("Search", placeholder="Title, composer or source", key="lib_q",
                            on_change=_first_page, icon=":material/search:")
    style = f[1].selectbox("Style", opts["style"], index=None, key="lib_style",
                           placeholder="Any style", on_change=_first_page)
    mood = f[2].selectbox("Mood", opts["mood"], index=None, key="lib_mood",
                          placeholder="Any mood", on_change=_first_page,
                          format_func=str.capitalize)
    soundtrack = f[3].selectbox("Soundtrack", opts["soundtrack"], index=None, key="lib_st",
                                placeholder="Any soundtrack", on_change=_first_page,
                                format_func=data.soundtrack_short)

    picked = ui.interactive(_ribbon(ss.lib_cluster), key="ribbon")
    if picked:  # a click on the ribbon toggles that cluster
        name = picked["id"]
        ss.lib_cluster = ([c for c in ss.lib_cluster if c != name] if name in ss.lib_cluster
                          else ss.lib_cluster + [name])
        _first_page()
        st.rerun()

    found = data.search(query, ss.lib_cluster, [style] if style else (), [mood] if mood else (),
                          [soundtrack] if soundtrack else ())
    col, desc = ss.lib_sort
    found = sorted(found, key=COLUMNS[col][1], reverse=desc)
    filtered = any(ss.get(k) for k in FILTERS)

    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    if filtered:
        c1.html(f'<p class="lp-sub" style="margin:0" role="status">{len(found):,} of {s["tracks"]:,} '
                f'tracks match your filters</p>')
        c2.button("Clear filters", on_click=_clear_filters, width="stretch", type="tertiary",
                  icon=":material/close:")
    else:
        c1.html('<p class="lp-sub" style="margin:0">Click a cluster above to filter by it, or a '
                "column heading to sort.</p>")

    if not found:
        st.html('<div class="lp-empty"><b>No tracks match</b>'
                "Try a shorter search, or clear the filters to see every track.</div>")
        return

    pages = max(1, -(-len(found) // PAGE_SIZE))
    ss.lib_page = min(ss.lib_page, pages - 1)
    act = ui.interactive(_table(found, ss.lib_sort, ss.lib_page), key="tracks")
    if not act:
        return
    if act["act"] == "sort":
        ss.lib_sort = (act["id"], not desc if act["id"] == col else False)
        _first_page()
        st.rerun()
    elif act["act"] == "page":
        ss.lib_page = max(0, min(pages - 1, ss.lib_page + (1 if act["id"] == "next" else -1)))
        st.rerun()
    elif act["act"] == "play":
        nav.play_now(int(act["id"]))
        nav.go("listen")
    elif act["act"] == "similar":
        nav.start_recommendation(int(act["id"]))
        nav.go("recommend")
    elif act["act"] == "map":
        nav.select_on_map(int(act["id"]))
        nav.go("map")
