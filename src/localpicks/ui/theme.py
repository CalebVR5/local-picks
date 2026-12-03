"""Global stylesheet for the LocalPicks app.

The look is a hi-fi listening room at night: deep spruce surfaces, ivory type
and one amber "dial lamp" accent. Colours that Streamlit's own widgets need
live in .streamlit/config.toml; everything else is here.
"""

from __future__ import annotations

import streamlit as st

CSS = r"""
:root {
  --ink: #0e181b; --ink-2: #132125; --panel: #182a2f; --panel-2: #1f353b; --line: #2b4349;
  --paper: #f1e9da; --dim: #a9bbb8; --faint: #869e9b;
  --amber: #f2a53c; --amber-2: #ffd08a; --sage: #8fc7a0; --coral: #ef6f52;
  --display: "Bricolage Grotesque", "Avenir Next", "Segoe UI", sans-serif;
  --ease: cubic-bezier(.2,.75,.2,1);
  --spring: cubic-bezier(.3,1.5,.5,1);
}

/* ---------- app frame ---------- */
.stApp { background: var(--ink); }
.stApp::before {
  content: ""; position: fixed; inset: -20vmax; pointer-events: none; z-index: 0;
  background:
    radial-gradient(40vmax 30vmax at 80% 14%, rgba(242,165,60,.17), transparent 70%),
    radial-gradient(34vmax 28vmax at 46% 58%, rgba(169,149,240,.09), transparent 70%),
    radial-gradient(44vmax 36vmax at 10% 88%, rgba(79,205,192,.13), transparent 70%);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1480px; padding: 2rem clamp(1.25rem, 3vw, 3rem) 4rem; }
[data-testid="stMain"] { position: relative; z-index: 1; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { border-right: 1px solid var(--line); background: linear-gradient(180deg, #10242a 0%, #0a1215 46%, #0d1a1c 100%); }
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { height: 1.2rem; padding: 0; }
.lp-brand { display: flex; align-items: center; gap: 14px; padding: 4px 4px 22px; }
.lp-brand-name { font: 700 1.55rem/1 var(--display); letter-spacing: -.02em; color: var(--paper); }
.lp-brand-tag { font-size: .8rem; color: var(--dim); margin-top: 5px; }

.lp-record {
  --size: 52px; width: var(--size); height: var(--size); border-radius: 50%; flex: none; position: relative;
  background:
    radial-gradient(circle, var(--ink) 0 5%, var(--label, var(--amber)) 5.5% 30%, transparent 30.5%),
    repeating-radial-gradient(circle, #0a0f10 0 2px, #1c2628 2px 3px);
  box-shadow: 0 0 0 1px #000, 0 6px 18px rgba(0,0,0,.5);
}
/* Records only turn while something is happening: a scan, a preview, or a hover. */
.lp-brand:hover .lp-record { animation: lp-spin 4s linear infinite; }
.stApp:has(.lp-pick.playing) .lp-seed .lp-record { animation: lp-spin 3s linear infinite; }
.lp-record::after {
  content: ""; position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(from 20deg, transparent 0 12%, rgba(255,255,255,.16) 18%, transparent 26% 62%, rgba(255,255,255,.1) 68%, transparent 76%);
}
@keyframes lp-spin { to { transform: rotate(360deg); } }

[data-testid="stSidebar"] [data-testid="stPageLink"] a {
  padding: 10px 12px; border-radius: 10px; gap: 12px; position: relative;
  transition: background .25s, transform .25s var(--ease);
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a p { font-weight: 500; font-size: 1rem; color: var(--dim); transition: color .2s; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover { background: var(--panel); transform: translateX(3px); }
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover p { color: var(--paper); }
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] { background: var(--panel); }
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] p { color: var(--paper); font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"]::before {
  content: ""; position: absolute; left: -1px; top: 22%; bottom: 22%; width: 3px; border-radius: 3px;
  background: var(--amber); box-shadow: 0 0 12px var(--amber); animation: lp-grow-y .45s var(--spring) both;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] [data-testid="stIconMaterial"] { color: var(--amber); }
@keyframes lp-grow-y { from { transform: scaleY(0); } }

.lp-side-card { margin-top: 26px; padding: 16px; border: 1px solid var(--line); border-radius: 14px; background: linear-gradient(180deg, var(--ink-2), transparent); }
.lp-side-card b { font: 600 1.5rem/1 var(--display); color: var(--paper); font-variant-numeric: tabular-nums; }
.lp-side-card span { color: var(--dim); font-size: .84rem; }
.lp-side-row { display: flex; align-items: baseline; gap: 8px; margin-top: 4px; }
.lp-side-note { margin-top: 14px; font-size: .8rem; color: var(--faint); line-height: 1.45; }

/* ---------- native widgets ---------- */
.stButton button, .stDownloadButton button { font-weight: 600; border-radius: 999px; padding: .5rem 1.25rem; transition: transform .2s var(--spring), box-shadow .25s, background .2s, border-color .2s; }
.stButton button:hover:not(:disabled), .stDownloadButton button:hover:not(:disabled) { transform: translateY(-2px); }
.stButton button:active:not(:disabled) { transform: translateY(0) scale(.97); }
.stButton button[kind="primary"] { color: #1b1204; background: linear-gradient(180deg, var(--amber-2), var(--amber)); border: 0; box-shadow: 0 0 0 0 rgba(242,165,60,.5), 0 8px 22px -8px rgba(242,165,60,.7); }
.stButton button[kind="primary"] p { color: #1b1204; }
.stButton button[kind="primary"]:hover:not(:disabled) { box-shadow: 0 0 0 5px rgba(242,165,60,.16), 0 12px 28px -8px rgba(242,165,60,.8); }
.stButton button:focus-visible, .stDownloadButton button:focus-visible { outline: 2px solid var(--amber-2); outline-offset: 3px; }
[data-testid="stTextInput"] input, [data-baseweb="select"] > div { background: var(--ink-2); }
[data-testid="stWidgetLabel"] p { color: var(--dim); font-size: .86rem; }
h1, h2, h3 { letter-spacing: -.02em; }

/* ---------- page header ---------- */
.lp-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px 32px; flex-wrap: wrap; margin-bottom: 6px; }
.lp-head h1 { font: 700 2.5rem/1.05 var(--display); letter-spacing: -.03em; margin: 0; padding: 0; color: var(--paper); }
.lp-head h1 span { display: inline-block; animation: lp-rise .5s var(--ease) both; animation-delay: calc(var(--i) * 60ms); }
.lp-head p { margin: 8px 0 0; max-width: 62ch; color: var(--dim); font-size: 1rem; line-height: 1.5; }
.lp-aside { display: flex; align-items: flex-end; gap: 28px; flex-wrap: wrap; }
.lp-fact b { display: block; font: 700 1.7rem/1 var(--display); letter-spacing: -.02em; color: var(--paper); font-variant-numeric: tabular-nums; }
.lp-fact:first-child b { color: var(--amber); }
.lp-fact > span { display: block; margin-top: 4px; color: var(--dim); font-size: .82rem; }
@keyframes lp-rise { from { opacity: 0; transform: translateY(.55em) rotate(2deg); filter: blur(6px); } }
@keyframes lp-fade { from { opacity: 0; } }
.lp-sample { display: inline-flex; align-items: center; gap: 8px; font-size: .82rem; color: var(--dim); border: 1px dashed var(--line); padding: 6px 12px; border-radius: 999px; white-space: nowrap; }
.lp-sample::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--amber); }

/* ---------- stat strip ---------- */
.lp-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); border: 1px solid var(--line); border-radius: 16px; overflow: hidden; background: var(--ink-2); margin: 22px 0 6px; }
.lp-stat { padding: 18px 22px; border-left: 1px solid var(--line); animation: lp-fade .6s both; animation-delay: calc(var(--i) * 90ms); }
.lp-stat:first-child { border-left: 0; }
.lp-stat b { display: block; font: 700 2.1rem/1 var(--display); letter-spacing: -.03em; color: var(--paper); font-variant-numeric: tabular-nums; }
.lp-stat.hot b { color: var(--amber); }
.lp-stat > span { display: block; margin-top: 6px; color: var(--dim); font-size: .88rem; }
.lp-count { counter-reset: n var(--lp-n); animation: lp-count 1.7s var(--ease) both; animation-delay: calc(var(--i, 0) * 90ms); }
.lp-count::after { content: counter(n); }
.lp-count.dec::before { content: "0."; }
.lp-count.dec::after { content: counter(n, decimal-leading-zero); }
@keyframes lp-count { from { --lp-n: 0; } to { --lp-n: var(--to); } }

.lp-h2 { font: 650 1.35rem/1.15 var(--display); letter-spacing: -.02em; margin: 22px 0 4px; color: var(--paper); }
.lp-sub { color: var(--dim); margin: 0 0 10px; font-size: .95rem; }

/* ---------- chips and covers ---------- */
.lp-chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; font-size: .78rem; line-height: 1.5; color: var(--paper); background: var(--panel); border: 1px solid var(--line); white-space: nowrap; }
.lp-chip.dot::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--c, var(--amber)); box-shadow: 0 0 8px var(--c, var(--amber)); }
.lp-chip.soft { color: var(--dim); background: transparent; }

.lp-cover { --s: 44px; width: var(--s); height: var(--s); flex: none; position: relative; }
.lp-cover .sleeve { position: absolute; inset: 0; border-radius: 6px; z-index: 1; overflow: hidden;
  background: radial-gradient(circle at var(--px, 70%) var(--py, 30%), rgba(255,255,255,.55) 0 9%, transparent 9.5%), radial-gradient(circle at var(--px, 70%) var(--py, 30%), rgba(14,24,27,.55) 0 34%, transparent 34.5%), linear-gradient(calc(var(--a, 40) * 1deg), var(--c, var(--amber)), color-mix(in srgb, var(--c, var(--amber)) 45%, #0e181b));
  box-shadow: 0 4px 12px rgba(0,0,0,.45); }
.lp-cover .disc { position: absolute; inset: 6%; border-radius: 50%; background: radial-gradient(circle, var(--ink) 0 6%, var(--c, var(--amber)) 6.5% 26%, transparent 26.5%), repeating-radial-gradient(circle, #10181a 0 1.5px, #33454a 1.5px 2.5px); box-shadow: 0 0 0 1px rgba(241,233,218,.28); transition: transform .55s var(--ease); }

/* ---------- empty state ---------- */
.lp-empty { padding: 56px 24px; text-align: center; color: var(--dim); border: 1px solid var(--line); border-radius: 14px; background: var(--ink-2); }
.lp-empty b { display: block; font: 650 1.3rem var(--display); color: var(--paper); margin-bottom: 6px; }

/* ---------- data tables ---------- */
.lp-tablewrap { border: 1px solid var(--line); border-radius: 14px; background: var(--ink-2); overflow-x: auto; }
.lp-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .9rem; }
.lp-table th { background: #101d21; text-align: left; font-weight: 600; font-size: .8rem; color: var(--dim); padding: 0 10px; height: 40px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.lp-table th:first-child { border-top-left-radius: 14px; padding-left: 18px; }
.lp-table th:last-child { border-top-right-radius: 14px; padding-right: 18px; }
.lp-table td { padding: 8px 10px; border-bottom: 1px solid rgba(43,67,73,.55); vertical-align: middle; color: var(--dim); white-space: nowrap; }
.lp-table td:first-child { padding-left: 18px; }
.lp-table td:last-child { padding-right: 18px; }
.lp-table tbody tr:last-child td { border-bottom: 0; }
.lp-table tbody tr { transition: background .15s; }
.lp-table tbody tr:hover, .lp-table tbody tr:focus-within { background: rgba(31,53,59,.7); }
.lp-table tbody { animation: lp-fade .25s both; }
.lp-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.lp-table td.num { color: var(--paper); }
.lp-song { display: flex; align-items: center; gap: 22px; min-width: 0; }
.lp-song .lp-cover { --s: 36px; }
.lp-table tr:hover .lp-song .disc { transform: translateX(42%) rotate(200deg); }
.lp-song .tx { min-width: 0; }
.lp-song b { display: block; font-weight: 600; color: var(--paper); overflow: hidden; text-overflow: ellipsis; max-width: 30ch; }
.lp-song span { display: block; font-size: .82rem; color: var(--dim); overflow: hidden; text-overflow: ellipsis; max-width: 30ch; }
.lp-dot { display: inline-flex; align-items: center; gap: 8px; color: var(--paper); }
.lp-dot::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--c); flex: none; }
.lp-sort { background: none; border: 0; padding: 4px 0; font: inherit; color: inherit; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; border-radius: 6px; transition: color .15s; }
th.num .lp-sort { flex-direction: row-reverse; }
.lp-sort:hover, .lp-sort.on { color: var(--paper); }
.lp-sort::after { content: ""; border: 4px solid transparent; border-bottom-color: currentColor; transform: translateY(-2px); opacity: 0; transition: transform .2s var(--ease), opacity .15s; }
.lp-sort:hover::after { opacity: .45; }
.lp-sort.on::after { opacity: 1; color: var(--amber); }
.lp-sort.desc::after { transform: translateY(2px) rotate(180deg); }
.lp-table .lp-acts { text-align: right; }
.lp-acts button, .lp-acts a { font: inherit; font-size: .84rem; font-weight: 600; color: var(--dim); background: none; border: 0; border-radius: 6px; padding: 5px 8px; cursor: pointer; text-decoration: none; transition: color .15s, background .15s; }
.lp-table tr:hover .lp-acts button, .lp-table tr:hover .lp-acts a { color: var(--amber-2); }
.lp-acts button:hover, .lp-acts a:hover { background: rgba(242,165,60,.14); }
.lp-acts .none { font-size: .84rem; color: var(--faint); padding: 5px 8px; }
.lp-tfoot { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; padding: 10px 18px; border-top: 1px solid var(--line); color: var(--dim); font-size: .86rem; font-variant-numeric: tabular-nums; }
.lp-pager { display: flex; align-items: center; gap: 8px; }
.lp-pager button { font: inherit; font-size: .84rem; font-weight: 600; color: var(--paper); background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 6px 12px; cursor: pointer; transition: background .15s, border-color .15s; }
.lp-pager button:hover:not(:disabled) { background: var(--panel-2); border-color: #46646b; }
.lp-pager button:disabled { color: var(--faint); cursor: default; opacity: .6; }
.lp-live :is(button, a):focus-visible { outline: 2px solid var(--amber-2); outline-offset: 2px; }
.lp-faint { color: var(--faint); }
@media (max-width: 1800px) { .lp-table .c-source, .lp-table .c-year { display: none; } }
@media (max-width: 1560px) { .lp-table .c-mood { display: none; } }
@media (max-width: 1500px) { .lp-table .c-key { display: none; } }
@media (max-width: 1100px) { .lp-table .c-key { display: none; } }
@media (max-width: 820px) { .lp-table .c-soundtrack, .lp-table .c-cluster, .lp-table .c-length, .lp-table .c-about { display: none; } }
@media (max-width: 560px) { .lp-table .c-bpm, .lp-table .c-size { display: none; } .lp-acts button { display: block; margin-left: auto; } .lp-song b { max-width: 18ch; } }

/* ---------- dropdown menus and select boxes ---------- */
[data-testid="stSelectboxVirtualDropdown"] { background: #1b2f35; border: 1px solid #3a565d; border-radius: 12px; box-shadow: 0 18px 44px -8px rgba(0,0,0,.7), 0 4px 12px rgba(0,0,0,.35); overflow: hidden; margin-top: 4px; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"] { padding: 0 14px; font-size: .92rem; color: var(--paper); transition: background .1s; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover { background: #29444b; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { background: rgba(242,165,60,.16); color: var(--amber-2); font-weight: 600; }
[data-baseweb="select"] > div { border-radius: 10px; min-height: 42px; transition: border-color .15s, box-shadow .15s; }
[data-baseweb="select"] > div:hover { border-color: #46646b; }
[data-baseweb="select"]:focus-within > div { border-color: var(--amber); box-shadow: 0 0 0 3px rgba(242,165,60,.18); }
[data-testid="stTextInput"] [data-baseweb="input"] { border-radius: 10px; min-height: 42px; }

/* ---------- pipeline console (scan and evaluation) ---------- */
.lp-pipe { display: grid; grid-template-columns: 300px 1fr; gap: 0; border: 1px solid var(--line); border-radius: 20px; overflow: hidden; background: linear-gradient(135deg, var(--panel), var(--ink-2) 60%); position: relative; }
.lp-deck { padding: 26px; display: flex; flex-direction: column; align-items: center; gap: 16px; border-right: 1px solid var(--line); background: radial-gradient(120% 80% at 50% 0%, rgba(242,165,60,.09), transparent 70%); }
.lp-platter { position: relative; width: 208px; height: 208px; }
.lp-platter svg { position: absolute; inset: 0; transform: rotate(-90deg); }
.lp-platter .track { fill: none; stroke: var(--line); stroke-width: 3; }
.lp-platter .prog { fill: none; stroke: var(--amber); stroke-width: 4; stroke-linecap: round; filter: drop-shadow(0 0 6px rgba(242,165,60,.8)); transition: stroke-dashoffset .25s linear; }
.lp-platter .lp-record { --size: 172px; position: absolute; left: 18px; top: 18px; }
.lp-pipe[data-state="running"] .lp-platter .lp-record { animation: lp-spin 2.2s linear infinite; }
.lp-arm { position: absolute; right: 2px; top: -4px; width: 12px; height: 118px; transform-origin: 6px 8px; transform: rotate(var(--arm, -24deg)); transition: transform .5s var(--ease); z-index: 3; }
.lp-arm::before { content: ""; position: absolute; left: 4px; top: 6px; width: 4px; height: 100px; border-radius: 3px; background: linear-gradient(90deg, #cfc7b6, #8d887c); }
.lp-arm::after { content: ""; position: absolute; left: -1px; bottom: 0; width: 14px; height: 22px; border-radius: 3px; background: var(--paper); box-shadow: 0 2px 6px rgba(0,0,0,.5); }
.lp-arm i { position: absolute; left: -2px; top: 0; width: 16px; height: 16px; border-radius: 50%; background: #2f474d; border: 2px solid #8d887c; }
.lp-readout { text-align: center; min-height: 74px; }
.lp-readout b { display: block; font: 700 2.3rem/1 var(--display); letter-spacing: -.03em; font-variant-numeric: tabular-nums; color: var(--paper); }
.lp-readout span { display: block; margin-top: 6px; color: var(--dim); font-size: .9rem; }
.lp-readout em { display: block; margin-top: 4px; font-style: normal; font-size: .8rem; color: var(--faint); max-width: 240px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; height: 1.2em; }
.lp-pipe[data-state="done"] .lp-readout b { color: var(--sage); animation: lp-pop .6s var(--spring); }
@keyframes lp-pop { from { transform: scale(.7); opacity: 0; } }
.lp-stages { padding: 22px 26px 0; display: flex; flex-direction: column; min-width: 0; }
.lp-stage { display: grid; grid-template-columns: 26px 1fr auto; gap: 4px 12px; align-items: center; padding: 9px 0; opacity: .5; transition: opacity .4s; }
.lp-stage[data-s="on"], .lp-stage[data-s="ok"] { opacity: 1; }
.lp-stage .pip { width: 22px; height: 22px; border-radius: 50%; border: 2px solid var(--line); display: grid; place-items: center; transition: border-color .3s, background .3s, box-shadow .3s; position: relative; }
.lp-stage[data-s="on"] .pip { border-color: var(--amber); box-shadow: 0 0 0 5px rgba(242,165,60,.14); }
.lp-stage[data-s="on"] .pip::after { content: ""; position: absolute; inset: -2px; border-radius: 50%; border: 2px solid transparent; border-top-color: var(--amber-2); animation: lp-spin .8s linear infinite; }
.lp-stage[data-s="ok"] .pip { border-color: var(--sage); background: var(--sage); animation: lp-pop .45s var(--spring); }
.lp-stage[data-s="ok"] .pip::before { content: ""; width: 9px; height: 5px; border: solid var(--ink); border-width: 0 0 2.5px 2.5px; transform: translateY(-1px) rotate(-45deg); }
.lp-stage .nm { font-weight: 600; color: var(--paper); }
.lp-stage .nm small { font-weight: 400; color: var(--dim); font-size: .84rem; margin-left: 10px; }
.lp-stage .ct { font-variant-numeric: tabular-nums; color: var(--dim); font-size: .86rem; }
.lp-stage .bar { grid-column: 2 / 4; height: 4px; border-radius: 4px; background: var(--line); overflow: hidden; }
.lp-stage .bar i { display: block; height: 100%; width: 100%; transform-origin: left; transform: scaleX(var(--p, 0)); background: linear-gradient(90deg, var(--amber), var(--amber-2)); border-radius: 4px; }
.lp-stage[data-s="ok"] .bar i { background: var(--sage); transition: background .5s; }
.lp-stage[data-s="on"] .bar { position: relative; }
.lp-stage[data-s="on"] .bar::after { content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, transparent, rgba(255,255,255,.5), transparent); transform: translateX(-100%); animation: lp-sheen 1.1s linear infinite; }
@keyframes lp-sheen { to { transform: translateX(100%); } }
.lp-spectrum { width: 100%; height: 74px; display: block; margin-top: auto; }
@media (max-width: 860px) { .lp-pipe { grid-template-columns: 1fr; } .lp-deck { border-right: 0; border-bottom: 1px solid var(--line); } }

/* ---------- recommendation picks ---------- */
.lp-seed { display: flex; align-items: center; gap: 22px; padding: 20px 24px; border: 1px solid var(--line); border-radius: 18px; background: linear-gradient(120deg, var(--panel), var(--ink-2)); margin: 8px 0 4px; flex-wrap: wrap; }
.lp-seed .lp-record { --size: 84px; }
.lp-seed h3 { font: 650 1.5rem/1.1 var(--display); margin: 0 0 4px; padding: 0; letter-spacing: -.02em; }
.lp-seed p { margin: 0 0 10px; color: var(--dim); }
.lp-seed .grow { flex: 1; min-width: 220px; }
.lp-refit { display: flex; align-items: center; gap: 14px; }
.lp-refit svg { width: 68px; height: 68px; transform: rotate(-90deg); }
.lp-refit circle { fill: none; stroke-width: 5; }
.lp-refit .t { stroke: #3a565d; }
.lp-refit .p { stroke: var(--amber); stroke-linecap: round; stroke-dasharray: 176; stroke-dashoffset: calc(176 - 176 * var(--p)); transition: stroke-dashoffset .8s var(--spring); filter: drop-shadow(0 0 5px rgba(242,165,60,.7)); }
.lp-refit b { font: 700 1.25rem var(--display); display: block; }
.lp-refit span { color: var(--dim); font-size: .84rem; }

.lp-picks { display: flex; flex-direction: column; gap: 12px; margin-top: 10px; }
.lp-pick { --d: calc(var(--i) * 85ms); display: grid; grid-template-columns: 54px 64px minmax(0, 1fr) minmax(190px, 270px) auto 62px; gap: 12px 18px; align-items: center; padding: 16px 22px 14px 14px; border: 1px solid var(--line); border-radius: 18px; background: var(--ink-2); position: relative; overflow: hidden; animation: lp-deal .75s var(--ease) both; animation-delay: var(--d); transition: border-color .3s, transform .3s var(--ease), background .3s; }
.lp-pick:hover { border-color: color-mix(in srgb, var(--c) 55%, var(--line)); transform: translateY(-2px); background: var(--panel); }
.lp-pick::before { content: ""; position: absolute; inset: 0; background: radial-gradient(400px 120px at 0% 0%, color-mix(in srgb, var(--c) 18%, transparent), transparent 70%); opacity: .7; pointer-events: none; }
@keyframes lp-deal { from { opacity: 0; transform: translateX(-40px) rotate(-1.5deg) scale(.97); filter: blur(4px); } }
.lp-rank { font: 700 2.2rem/1 var(--display); letter-spacing: -.04em; color: var(--faint); text-align: center; font-variant-numeric: tabular-nums; }
.lp-pick:nth-child(-n+3) .lp-rank { color: var(--amber); }
.lp-pick .lp-cover { --s: 64px; }
.lp-pick:hover .disc, .lp-pick.playing .disc { transform: translateX(46%); }
.lp-pick.playing .disc { animation: lp-disc-spin 1.8s linear infinite; }
@keyframes lp-disc-spin { from { transform: translateX(46%) rotate(0); } to { transform: translateX(46%) rotate(360deg); } }
.lp-pick-ttl { min-width: 0; padding-left: 26px; }
.lp-pick-ttl b { display: block; font: 650 1.16rem/1.2 var(--display); letter-spacing: -.01em; color: var(--paper); }
.lp-pick-ttl span { color: var(--dim); font-size: .88rem; }
.lp-match { position: relative; width: 62px; height: 62px; }
.lp-match svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.lp-match circle { fill: none; stroke-width: 4.5; }
.lp-match .t { stroke: var(--line); }
.lp-match .p { stroke: var(--amber); stroke-linecap: round; stroke-dasharray: 163.4; stroke-dashoffset: 163.4; animation: lp-ring 1.3s var(--ease) forwards; animation-delay: calc(var(--d) + 250ms); }
@keyframes lp-ring { to { stroke-dashoffset: calc(163.4 - 163.4 * var(--score)); } }
.lp-match b { position: absolute; inset: 0; display: grid; place-items: center; font: 700 1.02rem var(--display); font-variant-numeric: tabular-nums; }
.lp-match b .lp-count { animation-delay: calc(var(--d) + 250ms); animation-duration: 1.3s; }
.lp-match b .lp-count::after { content: counter(n) "%"; }
.lp-pick .lp-reasons { grid-column: 2 / -1; }
.lp-reasons { display: flex; flex-wrap: wrap; gap: 7px; }
.lp-reason { display: inline-flex; align-items: center; gap: 8px; padding: 5px 11px; border-radius: 10px; background: rgba(255,255,255,.04); border: 1px solid var(--line); font-size: .83rem; animation: lp-reason .5s var(--spring) both; animation-delay: calc(var(--d) + 420ms + var(--j) * 90ms); }
@keyframes lp-reason { from { opacity: 0; transform: scale(.8) translateY(6px); } }
.lp-reason b { font-weight: 600; color: var(--paper); }
.lp-reason span { color: var(--dim); font-variant-numeric: tabular-nums; }
.lp-twin { display: grid; gap: 2px; width: 34px; }
.lp-twin i { height: 3px; border-radius: 2px; background: var(--amber); transform-origin: left; width: calc(var(--w) * 100%); animation: lp-grow-x .8s var(--ease) both; animation-delay: calc(var(--d) + 600ms); }
.lp-twin i + i { background: var(--dim); }
@keyframes lp-grow-x { from { transform: scaleX(0); } }
.lp-prev { display: flex; align-items: center; gap: 12px; }
.lp-play { width: 38px; height: 38px; flex: none; border-radius: 50%; border: 1px solid var(--line); background: var(--panel-2); color: var(--paper); cursor: pointer; display: grid; place-items: center; transition: transform .2s var(--spring), background .2s, border-color .2s; padding: 0; }
.lp-play:hover { transform: scale(1.1); border-color: var(--amber); }
.lp-play:focus-visible, .lp-stars button:focus-visible, .lp-legend button:focus-visible { outline: 2px solid var(--amber-2); outline-offset: 2px; }
.lp-play::before { content: ""; border-style: solid; border-width: 6px 0 6px 10px; border-color: transparent transparent transparent currentColor; margin-left: 3px; transition: all .2s; }
.lp-pick.playing .lp-play { background: var(--amber); color: #1b1204; border-color: var(--amber); box-shadow: 0 0 0 6px rgba(242,165,60,.15); }
.lp-pick.playing .lp-play::before { border-width: 0 3.5px; border-color: currentColor; width: 4px; height: 12px; margin: 0; border-style: solid; border-top: 0; border-bottom: 0; }
.lp-wave { position: relative; flex: 1; height: 38px; }
.lp-wave div { position: absolute; inset: 0; display: flex; align-items: center; gap: 2px; }
.lp-wave i { flex: 1; height: calc(var(--h) * 100%); min-height: 2px; border-radius: 2px; background: var(--line); }
.lp-wave .hot { clip-path: inset(0 100% 0 0); }
.lp-wave .hot i { background: var(--amber); box-shadow: 0 0 6px rgba(242,165,60,.6); }
.lp-pick.playing .lp-wave .hot { animation: lp-playhead var(--len, 9s) linear forwards; }
.lp-pick.playing .lp-wave .cold i { animation: lp-bounce .9s ease-in-out infinite alternate; animation-delay: calc(var(--k) * -70ms); }
@keyframes lp-playhead { to { clip-path: inset(0 0 0 0); } }
@keyframes lp-bounce { to { transform: scaleY(.55); } }
.lp-prev small { display: block; color: var(--faint); font-size: .74rem; position: absolute; }
.lp-stars { display: flex; gap: 2px; position: relative; }
.lp-stars button { background: none; border: 0; padding: 3px; cursor: pointer; color: var(--line); transition: transform .2s var(--spring), color .15s; line-height: 0; }
.lp-stars button svg { width: 24px; height: 24px; fill: currentColor; stroke: var(--faint); stroke-width: 1.2; }
.lp-stars button.lit { color: var(--amber); }
.lp-stars button.lit svg { stroke: var(--amber); filter: drop-shadow(0 0 5px rgba(242,165,60,.6)); }
.lp-stars:hover button { color: var(--amber-2); }
.lp-stars button:hover ~ button { color: var(--line); }
.lp-stars button:hover { transform: scale(1.25) rotate(-8deg); }
.lp-stars button.pop { animation: lp-star .5s var(--spring); animation-delay: calc(var(--n) * 55ms); }
@keyframes lp-star { 0% { transform: scale(.3) rotate(-40deg); } 60% { transform: scale(1.45) rotate(10deg); } }
.lp-spark { position: absolute; left: 0; top: 50%; width: 5px; height: 5px; border-radius: 50%; background: var(--amber-2); pointer-events: none; animation: lp-spark .7s var(--ease) forwards; }
@keyframes lp-spark { to { transform: translate(var(--dx), var(--dy)) scale(0); opacity: 0; } }
@media (max-width: 1100px) { .lp-pick { grid-template-columns: 44px 64px minmax(0, 1fr) 62px; } .lp-pick .lp-prev { grid-column: 1 / 4; grid-row: 3; } .lp-pick .lp-stars { grid-column: 4; grid-row: 3; justify-self: end; } .lp-pick .lp-match { grid-column: 4; grid-row: 1; } .lp-pick .lp-reasons { grid-column: 1 / -1; grid-row: 2; } }
@media (max-width: 560px) { .lp-pick .lp-prev { grid-column: 1 / -1; } .lp-pick .lp-stars { grid-column: 1 / -1; grid-row: 4; justify-self: start; } }

/* ---------- map ---------- */
.lp-map { position: relative; border: 1px solid var(--line); border-radius: 20px; overflow: hidden; background: radial-gradient(90% 80% at 50% 45%, #14262b, #0b1417 85%); }
.lp-map canvas { display: block; width: 100%; height: clamp(460px, 68vh, 760px); }
.lp-tip { position: absolute; pointer-events: none; padding: 8px 12px; border-radius: 10px; background: rgba(14,24,27,.94); border: 1px solid var(--line); font-size: .84rem; transform: translate(-50%, calc(-100% - 16px)); opacity: 0; transition: opacity .15s; white-space: nowrap; z-index: 3; box-shadow: 0 8px 24px rgba(0,0,0,.5); }
.lp-tip b { display: block; color: var(--paper); font-weight: 600; }
.lp-tip span { color: var(--dim); }
.lp-legend { display: flex; flex-wrap: wrap; gap: 6px; padding: 12px 14px; border-top: 1px solid var(--line); background: rgba(14,24,27,.6); }
.lp-legend button { display: inline-flex; align-items: center; gap: 8px; padding: 5px 11px; border-radius: 999px; border: 1px solid transparent; background: none; color: var(--dim); font: inherit; font-size: .84rem; cursor: pointer; transition: background .2s, color .2s, border-color .2s; animation: lp-fade .5s both; animation-delay: calc(var(--i) * 40ms); }
.lp-legend button::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: var(--c); box-shadow: 0 0 8px var(--c); }
.lp-legend button:hover { background: var(--panel); color: var(--paper); border-color: var(--line); }
.lp-detail { border: 1px solid var(--line); border-radius: 20px; background: var(--ink-2); padding: 22px; animation: lp-slide .5s var(--ease) both; }
@keyframes lp-slide { from { opacity: 0; transform: translateX(24px); } }
.lp-detail .top { display: flex; gap: 16px; align-items: center; }
.lp-detail .lp-cover { --s: 72px; }
.lp-detail .lp-cover .disc { transform: translateX(40%); animation: lp-disc-in .8s var(--ease) both; }
@keyframes lp-disc-in { from { transform: translateX(0); } }
.lp-detail h3 { font: 650 1.3rem/1.15 var(--display); margin: 0; padding: 0 30px 0 26px; letter-spacing: -.02em; }
.lp-detail .by { color: var(--dim); font-size: .9rem; padding-left: 26px; }
.lp-facts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 16px; margin: 20px 0 6px; }
.lp-facts div span { display: block; color: var(--faint); font-size: .78rem; }
.lp-facts div b { font-weight: 600; font-variant-numeric: tabular-nums; }
.lp-nb, .lp-cl { display: grid; grid-template-columns: 10px 1fr 44px; gap: 10px; align-items: center; width: 100%; padding: 8px 8px; margin: 0 -8px; width: calc(100% + 16px); border: 0; border-top: 1px solid rgba(43,67,73,.6); background: none; color: inherit; font: inherit; text-align: left; cursor: pointer; border-radius: 8px; transition: background .15s; animation: lp-row .4s var(--ease) both; animation-delay: calc(120ms + var(--i) * 45ms); }
.lp-nb:hover, .lp-cl:hover { background: var(--panel-2); }
.lp-nb::before, .lp-cl::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: var(--c); box-shadow: 0 0 8px var(--c); }
.lp-nb .nm, .lp-cl .nm { min-width: 0; display: block; }
.lp-nb b, .lp-cl b { display: block; font-weight: 600; font-size: .92rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lp-nb .sim, .lp-cl .sim { display: block; height: 3px; border-radius: 3px; background: var(--line); margin-top: 5px; overflow: hidden; }
.lp-nb .sim i, .lp-cl .sim i { display: block; height: 100%; width: calc(var(--w) * 100%); background: var(--c); transform-origin: left; animation: lp-grow-x .7s var(--ease) both; animation-delay: calc(220ms + var(--i) * 45ms); }
.lp-nb em, .lp-cl em { font-style: normal; font-variant-numeric: tabular-nums; color: var(--dim); font-size: .86rem; text-align: right; }
.lp-detail { position: relative; }
.lp-detail h4 { font: 650 1.02rem var(--display); margin: 18px 0 2px; padding: 0; }
.lp-x { position: absolute; top: 12px; right: 12px; width: 32px; height: 32px; border-radius: 50%; border: 1px solid var(--line); background: var(--panel); cursor: pointer; transition: background .15s, border-color .15s; }
.lp-x::before, .lp-x::after { content: ""; position: absolute; left: 9px; right: 9px; top: 50%; height: 1.5px; background: var(--paper); transform: rotate(45deg); }
.lp-x::after { transform: rotate(-45deg); }
.lp-x:hover { background: var(--panel-2); border-color: var(--dim); }
/* ---------- evaluation charts ---------- */
.lp-card { border: 1px solid var(--line); border-radius: 20px; background: var(--ink-2); padding: 24px 26px; height: 100%; }
.lp-card h3 { font: 650 1.2rem/1.2 var(--display); margin: 0 0 2px; padding: 0; letter-spacing: -.02em; }
.lp-card > p { color: var(--dim); font-size: .9rem; margin: 0 0 18px; }
.lp-bars { display: grid; gap: 14px; }
.lp-bar { display: grid; grid-template-columns: 118px 1fr; gap: 14px; align-items: center; }
.lp-bar > span { color: var(--dim); font-size: .92rem; text-align: right; }
.lp-bar.ours > span { color: var(--paper); font-weight: 600; }
.lp-bar .pair { display: grid; gap: 4px; }
.lp-bar .ln { display: flex; align-items: center; gap: 10px; }
.lp-bar .ln i { height: 12px; border-radius: 3px 6px 6px 3px; width: calc(var(--v) * 100%); background: #4d6a70; transform-origin: left; animation: lp-grow-x 1.1s var(--ease) both; animation-delay: calc(var(--i) * 110ms); }
.lp-bar .ln + .ln i { background: #35505a; }
.lp-bar.ours .ln i { background: linear-gradient(90deg, var(--amber), var(--amber-2)); box-shadow: 0 0 14px rgba(242,165,60,.45); }
.lp-bar.ours .ln + .ln i { background: linear-gradient(90deg, #b9762a, var(--amber)); box-shadow: none; }
.lp-bar .ln b { font-size: .84rem; font-variant-numeric: tabular-nums; font-weight: 600; color: var(--dim); animation: lp-fade .5s both; animation-delay: calc(700ms + var(--i) * 110ms); }
.lp-bar.ours .ln b { color: var(--paper); }
.lp-table td.c-cluster .lp-dot { display: inline-block; max-width: 210px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: middle; }
.lp-table td.c-cluster .lp-dot::before { display: inline-block; margin-right: 8px; vertical-align: 1px; }
/* ---------- inline preview loading ---------- */
.lp-pick.loading .lp-play { border-color: var(--amber); animation: lp-pulse 1s ease-in-out infinite; }
@keyframes lp-pulse { 50% { box-shadow: 0 0 0 7px rgba(242,165,60,.18); } }

/* ---------- Listen page player ---------- */
.lp-player { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(260px, 1fr); gap: 18px; align-items: start; }
@media (max-width: 980px) { .lp-player { grid-template-columns: 1fr; } }
.lp-now { --c: var(--amber); display: grid; grid-template-columns: 240px minmax(0, 1fr); gap: 18px 26px; padding: 26px; border: 1px solid var(--line); border-radius: 22px;
  background: radial-gradient(120% 90% at 0% 0%, color-mix(in srgb, var(--c) 16%, transparent), transparent 60%), linear-gradient(140deg, var(--panel), var(--ink-2)); animation: lp-fade .5s both; }
@media (max-width: 620px) { .lp-now { grid-template-columns: 1fr; } .lp-deckart { padding-right: 0; } }
.lp-deckart { padding-right: 72px; } /* room for the record when it slides out to play */
.lp-deckart .lp-cover { --s: 168px; }
.lp-deckart .lp-cover .disc { transition: transform .8s var(--ease); }
.lp-player.playing .lp-deckart .disc { transform: translateX(34%); animation: lp-disc-spin 2.4s linear infinite; }
.lp-nowtx { min-width: 0; align-self: center; }
.lp-kicker { font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: var(--amber); font-weight: 600; }
.lp-nowtx h3 { font: 680 clamp(1.5rem, 2.4vw, 2.1rem)/1.08 var(--display); letter-spacing: -.025em; margin: 6px 0 6px; padding: 0; overflow-wrap: anywhere; }
.lp-nowtx p { margin: 0 0 12px; color: var(--dim); }
.lp-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.lp-transport { grid-column: 1 / -1; display: flex; align-items: center; gap: 16px; }
.lp-bigplay { width: 58px; height: 58px; flex: none; border-radius: 50%; border: 0; cursor: pointer; display: grid; place-items: center; padding: 0;
  background: linear-gradient(150deg, var(--amber-2), var(--amber)); color: #1b1204; box-shadow: 0 6px 22px rgba(242,165,60,.35); transition: transform .2s var(--spring), box-shadow .2s; }
.lp-bigplay:hover { transform: scale(1.07); box-shadow: 0 8px 30px rgba(242,165,60,.5); }
.lp-bigplay:disabled { background: var(--panel-2); color: var(--faint); box-shadow: none; cursor: not-allowed; transform: none; }
.lp-bigplay::before { content: ""; border-style: solid; border-width: 10px 0 10px 16px; border-color: transparent transparent transparent currentColor; margin-left: 5px; }
.lp-player.playing .lp-bigplay::before { width: 6px; height: 20px; border-width: 0 6px; border-style: solid; border-color: currentColor; border-top: 0; border-bottom: 0; margin: 0; box-sizing: content-box; }
.lp-bigplay:focus-visible, .lp-skip:focus-visible, .lp-q button:focus-visible { outline: 2px solid var(--amber-2); outline-offset: 3px; }
.lp-progress { flex: 1; min-width: 0; }
.lp-bar2 { height: 8px; border-radius: 8px; background: var(--line); overflow: hidden; }
.lp-bar2 i { display: block; height: 100%; background: linear-gradient(90deg, var(--amber), var(--amber-2)); transform-origin: left; transform: scaleX(0); box-shadow: 0 0 10px rgba(242,165,60,.5); transition: transform .25s linear; }
.lp-times { display: flex; justify-content: space-between; font-size: .8rem; color: var(--faint); margin-top: 6px; font-variant-numeric: tabular-nums; }
.lp-skip { font: inherit; font-weight: 600; font-size: .92rem; color: var(--paper); background: var(--panel-2); border: 1px solid var(--line); border-radius: 999px; padding: 9px 18px; cursor: pointer; transition: border-color .2s, background .2s; }
.lp-skip:hover { border-color: var(--amber); background: rgba(242,165,60,.12); }
.lp-clipwarn { grid-column: 1 / -1; padding: 10px 14px; border-radius: 12px; border: 1px solid rgba(239,111,82,.5); background: rgba(239,111,82,.1); color: var(--paper); font-size: .9rem; }
.lp-rate { grid-column: 1 / -1; display: flex; align-items: center; gap: 14px; }
.lp-rate > span { color: var(--dim); font-size: .9rem; }
.lp-now .lp-reasons, .lp-about { grid-column: 1 / -1; }
.lp-about { margin: 0; color: var(--dim); font-size: .92rem; line-height: 1.5; }
.lp-queue { border: 1px solid var(--line); border-radius: 22px; background: var(--ink-2); padding: 18px 14px 14px; }
.lp-queue h4 { margin: 0 8px 10px; padding: 0; font: 650 1.05rem var(--display); }
.lp-queue ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; max-height: 520px; overflow-y: auto; }
.lp-q > div, .lp-q > button { width: 100%; display: flex; align-items: center; gap: 11px; padding: 8px 10px; border-radius: 12px; border: 0; background: none; text-align: left; font: inherit; color: inherit; }
.lp-q > button { cursor: pointer; transition: background .15s; }
.lp-q > button:hover { background: var(--panel); }
.lp-q .mark { width: 9px; height: 9px; border-radius: 50%; flex: none; background: var(--c); box-shadow: 0 0 8px var(--c); }
.lp-q .tx { min-width: 0; flex: 1; display: grid; }
.lp-q .tx b { font-weight: 600; font-size: .9rem; color: var(--paper); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lp-q .tx span { font-size: .78rem; color: var(--faint); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lp-q em { font-style: normal; font-size: .7rem; letter-spacing: .05em; text-transform: uppercase; color: var(--faint); border: 1px solid var(--line); border-radius: 999px; padding: 1px 7px; }
.lp-q em.sk { color: var(--coral); border-color: rgba(239,111,82,.45); }
.lp-q.current > div { background: var(--panel); box-shadow: inset 3px 0 0 var(--amber); }
.lp-q.current .tx b { color: var(--amber-2); }
.lp-q.played, .lp-q.skipped { opacity: .55; }
.lp-qnote { margin: 10px 8px 0; font-size: .78rem; color: var(--faint); }
.lp-weights { height: auto; }
.lp-weights .lp-bar { grid-template-columns: 118px 1fr 48px; }
.lp-weights .lp-bar .ln i { max-width: calc(100% - 48px); width: calc(var(--v) * 200%); }
.lp-weights .lp-bar em { font-style: normal; font-size: .8rem; font-variant-numeric: tabular-nums; text-align: right; }
.lp-weights .lp-bar em.up { color: var(--sage); }
.lp-weights .lp-bar em.down { color: var(--coral); }
.lp-key { display: flex; gap: 18px; color: var(--dim); font-size: .82rem; margin-top: 18px; }
.lp-key i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; background: #4d6a70; margin-right: 7px; vertical-align: -1px; }
.lp-key span + span i { background: #35505a; }
.lp-line svg { width: 100%; height: auto; overflow: visible; display: block; }
.lp-line .grid { stroke: var(--line); stroke-width: 1; stroke-dasharray: 2 5; }
.lp-line text { fill: var(--dim); font-size: 14px; font-family: inherit; }
.lp-line .curve { fill: none; stroke: var(--amber); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 1; stroke-dashoffset: 1; animation: lp-draw 2s var(--ease) .3s forwards; filter: drop-shadow(0 0 6px rgba(242,165,60,.6)); }
.lp-line .area { fill: url(#lp-area); opacity: 0; animation: lp-fade 1s 1.4s forwards; }
.lp-line .base { stroke: var(--faint); stroke-width: 1.5; stroke-dasharray: 5 5; }
.lp-line .refit { fill: var(--ink-2); stroke: var(--amber); stroke-width: 2; opacity: 0; animation: lp-dot .4s var(--spring) forwards; animation-delay: calc(.3s + var(--t) * 2s); transform-box: fill-box; transform-origin: center; }
@keyframes lp-draw { to { stroke-dashoffset: 0; } }
@keyframes lp-dot { from { opacity: 0; transform: scale(0); } to { opacity: 1; transform: scale(1); } }
.lp-file { display: grid; grid-template-columns: 40px 1fr; gap: 14px; align-items: center; }
.lp-file .ico { width: 40px; height: 48px; border-radius: 6px 14px 6px 6px; background: var(--panel-2); border: 1px solid var(--line); display: grid; place-items: end center; padding-bottom: 6px; font-size: .66rem; font-weight: 700; color: var(--amber); }
.lp-file .ico.png { color: var(--sage); }
.lp-file b { display: block; font-weight: 600; font-size: .93rem; word-break: break-all; }
.lp-file span { color: var(--dim); font-size: .84rem; }

/* ---------- browser surfaces ---------- */
::selection { background: rgba(242,165,60,.35); color: var(--paper); }
html { scrollbar-color: #35505a transparent; scrollbar-width: thin; caret-color: var(--amber); }

/* ---------- sidebar cluster mix ---------- */
.lp-side-mix { display: flex; gap: 2px; height: 10px; margin: 16px 0 8px; border-radius: 5px; overflow: hidden; }
.lp-side-mix i { background: var(--c); transform-origin: left; animation: lp-grow-x .7s var(--ease) both; animation-delay: calc(var(--i) * 50ms); }

/* ---------- cluster ribbon (library filter) ---------- */
.lp-mix { display: flex; gap: 4px; margin: 2px 0 4px; }
.lp-mix button { min-width: 0; height: 46px; padding: 0 12px; border: 0; border-radius: 9px; cursor: pointer; text-align: left; font: inherit; color: #10181a; background: var(--c); display: flex; flex-direction: column; justify-content: center; overflow: hidden; transform-origin: left; animation: lp-grow-x .6s var(--ease) both; animation-delay: calc(var(--i) * 45ms); transition: filter .15s, opacity .2s, transform .2s var(--ease), box-shadow .2s; }
.lp-mix button b { font-size: .8rem; font-weight: 700; line-height: 1.15; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lp-mix button span { font-size: .76rem; font-variant-numeric: tabular-nums; opacity: .8; }
.lp-mix button:hover { filter: brightness(1.12); transform: translateY(-2px); }
.lp-mix button.off { opacity: .32; }
.lp-mix button.off:hover { opacity: .7; }
.lp-mix button.on { box-shadow: 0 0 0 2px var(--ink), 0 0 0 4px var(--c); }
@media (max-width: 900px) { .lp-mix { flex-wrap: wrap; } .lp-mix button { flex: 1 1 30% !important; } }

/* ---------- starter gallery (recommend) ---------- */
.lp-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; margin-top: 8px; }
.lp-sug { display: flex; align-items: center; gap: 30px; padding: 16px 18px; border: 1px solid var(--line); border-radius: 16px; background: linear-gradient(120deg, color-mix(in srgb, var(--c) 16%, var(--ink-2)), var(--ink-2) 70%); color: inherit; font: inherit; text-align: left; cursor: pointer; animation: lp-row .45s var(--ease) both; animation-delay: calc(var(--i) * 45ms); transition: border-color .2s, transform .2s var(--ease), background .2s; }
.lp-sug .lp-cover { --s: 66px; }
.lp-sug:hover { border-color: var(--c); transform: translateY(-3px); }
.lp-sug:hover .disc { transform: translateX(44%) rotate(180deg); }
.lp-sug .tx { min-width: 0; display: block; }
.lp-sug b { display: block; font: 650 1.05rem/1.2 var(--display); color: var(--paper); }
.lp-sug .tx > span { display: block; color: var(--dim); font-size: .86rem; margin-top: 2px; }
.lp-sug em { display: block; font-style: normal; font-size: .8rem; margin-top: 6px; color: color-mix(in srgb, var(--c) 70%, var(--paper)); }
.lp-more { font: inherit; font-size: .8rem; font-weight: 600; color: var(--dim); background: transparent; border: 1px solid var(--line); border-radius: 999px; padding: 4px 11px; cursor: pointer; white-space: nowrap; transition: color .15s, border-color .15s, background .15s; }
.lp-more:hover { color: #1b1204; background: var(--amber); border-color: var(--amber); }
.lp-reasons .lp-more { margin-left: auto; align-self: center; }

/* ---------- placeholders and rules ---------- */
.lp-card.ghost h3, .lp-card.ghost > p { opacity: .75; }
.lp-bar .ln.wait { height: 12px; width: 62%; border-radius: 3px 6px 6px 3px; background: #223a40; }
.lp-bar .ln.wait + .ln.wait { width: 54%; }
.lp-rule { height: 1px; background: var(--line); margin: -6px 0; }

@media (prefers-reduced-motion: reduce) {
  .stApp::before, [class^="lp-"], [class*=" lp-"], [class^="lp-"] *, [class^="lp-"]::before, [class^="lp-"]::after {
    animation-duration: .01s !important; animation-delay: 0s !important; animation-iteration-count: 1 !important; transition-duration: .01s !important;
  }
}
"""


# Streamlit strips <style> tags from st.html, so the stylesheet rides in on a
# component that is mounted without style isolation. Its script registers the
# animatable counter property that the count-up numbers use.
_JS = """
export default function () {
  try {
    CSS.registerProperty({ name: '--lp-n', syntax: '<integer>', inherits: false, initialValue: '0' });
  } catch (e) { /* already registered */ }
}
"""

_theme = st.components.v2.component("lp_theme", css=CSS, js=_JS, isolate_styles=False)


def inject() -> None:
    _theme(key="lp_theme")
