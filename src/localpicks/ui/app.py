"""LocalPicks Streamlit app.

Run from the project root:

    uv run streamlit run src/localpicks/ui/app.py

Library, Recommend, Listen and Map read the real library through localpicks.ui.data.
The folder scan and the Evaluate page still show sample runs.
"""

from __future__ import annotations

import streamlit as st

from localpicks.ui import data, sample, theme
from localpicks.ui.views import evaluate, library, listen, map as map_view, recommend

st.set_page_config(page_title="LocalPicks", page_icon=":material/album:", layout="wide",
                   initial_sidebar_state="auto")
theme.inject()

PAGES = {
    "library": st.Page(library.render, title="Library", icon=":material/library_music:",
                       url_path="library", default=True),
    "recommend": st.Page(recommend.render, title="Recommend", icon=":material/auto_awesome:",
                         url_path="recommend"),
    "listen": st.Page(listen.render, title="Listen", icon=":material/headphones:",
                      url_path="listen"),
    "map": st.Page(map_view.render, title="Map", icon=":material/bubble_chart:", url_path="map"),
    "evaluate": st.Page(evaluate.render, title="Evaluate", icon=":material/monitoring:",
                        url_path="evaluate"),
}
st.session_state["_pages"] = PAGES
current = st.navigation(list(PAGES.values()), position="hidden")

with st.sidebar:
    st.html('<div class="lp-brand"><div class="lp-record"></div><div>'
            '<div class="lp-brand-name">LocalPicks</div>'
            '<div class="lp-brand-tag">Picks from the music you own</div></div></div>')
    for page in PAGES.values():
        st.page_link(page, label=page.title, icon=page.icon)
    s = data.library_stats()
    mix = "".join(f'<i style="flex:{c["count"]};--c:{c["color"]};--i:{i}" '
                  f'title="{c["name"]}: {c["count"]} tracks"></i>'
                  for i, c in enumerate(data.cluster_summary()))
    note = ('<div class="lp-side-note">The folder scan and the Evaluate page still show '
            "sample runs.</div>") if sample.IS_SAMPLE else ""
    st.html(f'<div class="lp-side-card">'
            f'<div class="lp-side-row"><b>{s["tracks"]:,}</b><span>tracks indexed</span></div>'
            f'<div class="lp-side-row"><b>{s["hours"]:.1f}</b><span>hours of audio</span></div>'
            f'<div class="lp-side-mix" role="img" aria-label="Share of tracks in each cluster">{mix}</div>'
            f'<span>{s["clusters"]} clusters by sound</span>{note}</div>')

current.run()
