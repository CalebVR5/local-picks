"""Evaluate page: run the evaluation suite and download its exports."""

from __future__ import annotations

import base64
import io
import zipfile
from datetime import datetime
from html import escape

import streamlit as st

from localpicks.ui import components as ui, sample


def _bars(methods: list[dict], ghost: bool = False) -> str:
    rows = ""
    for i, m in enumerate(methods):
        cls = "lp-bar ours" if m["kind"] == "ours" else "lp-bar"
        if ghost:  # methods are known before a run; their scores are not
            rows += (f'<div class="{cls}"><span>{escape(m["method"])}</span><div class="pair">'
                     '<div class="ln wait"></div><div class="ln wait"></div></div></div>')
            continue
        rows += (f'<div class="{cls}" style="--i:{i}"><span>{escape(m["method"])}</span><div class="pair">'
                 f'<div class="ln"><i style="--v:{m["precision"]}"></i><b>{m["precision"]:.2f}</b></div>'
                 f'<div class="ln"><i style="--v:{m["ndcg"]}"></i><b>{m["ndcg"]:.2f}</b></div></div></div>')
    return (f'<div class="lp-card{" ghost" if ghost else ""}"><h3>Ranking quality against baselines</h3>'
            "<p>Higher is better. Scores run from 0 to 1 over 30 judged seed songs.</p>"
            f'<div class="lp-bars">{rows}</div>'
            '<div class="lp-key"><span><i></i>Precision@10 (upper bar)</span>'
            "<span><i></i>nDCG@10 (lower bar)</span></div></div>")


def _curve(points: list[dict], baseline: float, ghost: bool = False) -> str:
    w, h, l, r, t, b = 560, 410, 50, 48, 16, 40
    lo, hi, n_max = 0.55, 0.75, points[-1]["ratings"]
    x = lambda n: l + (w - l - r) * n / n_max
    y = lambda v: t + (h - t - b) * (1 - (v - lo) / (hi - lo))
    path = " ".join(f'{"M" if i == 0 else "L"}{x(p["ratings"]):.1f} {y(p["ndcg"]):.1f}'
                    for i, p in enumerate(points))
    area = f'{path} L{x(n_max):.1f} {y(lo):.1f} L{x(0):.1f} {y(lo):.1f} Z'
    grid = "".join(f'<line class="grid" x1="{l}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{l - 10}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>'
                   for v in (0.55, 0.60, 0.65, 0.70, 0.75))
    ticks = "".join(f'<text x="{x(n):.1f}" y="{h - 12}" text-anchor="middle">{n}</text>'
                    for n in range(0, n_max + 1, 50))
    dots = "".join(f'<circle class="refit" cx="{x(p["ratings"]):.1f}" cy="{y(p["ndcg"]):.1f}" r="4.5" '
                   f'style="--t:{p["ratings"] / n_max:.2f}"><title>{p["ratings"]} ratings: {p["ndcg"]:.3f}</title></circle>'
                   for p in points if p["ratings"] and p["ratings"] % 50 == 0)
    last = points[-1]
    if ghost:
        return ('<div class="lp-card lp-line ghost"><h3>Learning from ratings</h3>'
                "<p>nDCG@10 as ratings accumulate. The ranker refits every 10 ratings.</p>"
                f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Empty chart. Run the evaluation to draw it.">'
                f'{grid}{ticks}<text x="{(l + w - r) / 2}" y="{h + 6}" text-anchor="middle">Ratings given</text>'
                f'<text x="{(l + w - r) / 2}" y="{(t + h - b) / 2}" text-anchor="middle" '
                'style="font-size:15px">No results yet</text></svg></div>')
    return (
        '<div class="lp-card lp-line"><h3>Learning from ratings</h3>'
        "<p>nDCG@10 as ratings accumulate. The ranker refits every 10 ratings.</p>"
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="nDCG at 10 rises from '
        f'{points[0]["ndcg"]:.2f} with no ratings to {last["ndcg"]:.2f} after {n_max} ratings.">'
        '<defs><linearGradient id="lp-area" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#f2a53c" stop-opacity=".28"/>'
        '<stop offset="1" stop-color="#f2a53c" stop-opacity="0"/></linearGradient></defs>'
        f'{grid}{ticks}<text x="{(l + w - r) / 2}" y="{h + 6}" text-anchor="middle">Ratings given</text>'
        f'<line class="base" x1="{l}" x2="{w - r}" y1="{y(baseline):.1f}" y2="{y(baseline):.1f}"/>'
        f'<text x="{w - r - 4}" y="{y(baseline) + 16:.1f}" text-anchor="end">Audio only, no ratings</text>'
        f'<path class="area" d="{area}"/><path class="curve" pathLength="1" d="{path}"/>{dots}'
        f'<text x="{x(n_max) + 9:.1f}" y="{y(last["ndcg"]) + 4:.1f}" '
        f'style="fill:#f1e9da;font-weight:600;font-size:15px">{last["ndcg"]:.2f}</text></svg></div>')


def render() -> None:
    ss = st.session_state
    ss.setdefault("eval_run", 0)
    ss.setdefault("eval_completed", 0)

    ui.page_head("Evaluate", "Measure the recommender against simple baselines, then download "
                 "the numbers and graphs.", sample=sample.IS_SAMPLE)

    ev = sample.evaluation()
    running = ss.eval_run != ss.eval_completed
    c1, c2 = st.columns([1, 5], vertical_alignment="center")
    if c1.button("Running" if running else ("Run again" if ss.eval_completed else "Run evaluation"), type="primary", width="stretch", disabled=running):
        ss.eval_run += 1
        st.rerun()
    c2.html('<p class="lp-sub" style="margin:0">Scores Precision@10 and nDCG@10 on '
            f'{ev["seeds"]} seed songs and replays {ev["ratings"]} ratings. Takes under a minute.</p>')

    finished = ui.pipeline(
        key="eval", run=ss.eval_run, completed=ss.eval_completed,
        stages=sample.EVAL_STAGES, total=ev["seeds"],
        idle=("Ready", "No evaluation has run yet"),
        running_text=f"Scoring {ev['seeds']} seed songs",
        done=("Done", "Evaluation finished"), duration_ms=7000,
    )
    if finished and ss.eval_completed != ss.eval_run:
        ss.eval_completed = ss.eval_run
        ss.eval_at = datetime.now()
        st.toast("Evaluation finished. These are sample results, not measurements.",
                 icon=":material/check_circle:")
        st.rerun()

    if not ss.eval_completed or running:
        ui.heading("Results", "The charts fill in when the run finishes.")
        a, b = st.columns(2, gap="medium")
        a.html(_bars(ev["methods"], ghost=True))
        with b:
            ui.raw(_curve(ev["learning_curve"], 0.6, ghost=True), key="eval_curve_ghost")
        return

    ours = next(m for m in ev["methods"] if m["kind"] == "ours")
    best_base = max((m for m in ev["methods"] if m["kind"] == "baseline"), key=lambda m: m["ndcg"])
    when = ss.get("eval_at")
    ui.heading("Results", f"Last run finished at {when:%-I:%M %p}." if when else "")
    ui.stats([(ours["precision"], "Precision@10, hybrid ranker"), (ours["ndcg"], "nDCG@10, hybrid ranker"),
              (best_base["ndcg"], f'nDCG@10, best baseline ({best_base["method"]})'),
              (ev["seeds"], "seed songs judged")], hot=0)

    a, b = st.columns(2, gap="medium")
    a.html(_bars(ev["methods"]))
    clap = next(m for m in ev["methods"] if m["method"] == "CLAP")
    with b:
        ui.raw(_curve(ev["learning_curve"], clap["ndcg"]), key="eval_curve")

    exports = sample.evaluation_exports()
    ready = [ex for ex in exports if ex["data"]]
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        ui.heading("Downloads", "CSV files hold the numbers behind each graph. "
                   "Graphs are saved as PNG files when the real evaluation runs.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for ex in ready:
            zf.writestr(ex["file"], ex["data"])
    c2.download_button(f"Download all {len(ready)} CSVs", data=buf.getvalue(), width="stretch",
                       file_name="localpicks_evaluation.zip", mime="application/zip",
                       icon=":material/folder_zip:", key="dl_all")
    rows = ""
    for ex in exports:
        kind = ex["file"].rsplit(".", 1)[-1].upper()
        if ex["data"]:
            href = f'data:{ex["mime"]};base64,{base64.b64encode(ex["data"]).decode()}'
            size = f'{max(1, round(len(ex["data"]) / 1024))} KB'
            action = (f'<a href="{href}" download="{escape(ex["file"])}" '
                      f'aria-label="Download {escape(ex["file"])}">Download</a>')
        else:
            size, action = "", '<span class="none">Not created yet</span>'
        rows += (f'<tr><td><b style="color:var(--paper);font-weight:600">{escape(ex["file"])}</b></td>'
                 f'<td class="c-kind">{kind}</td><td class="c-about">{escape(ex["about"])}</td>'
                 f'<td class="c-size num">{size}</td><td class="lp-acts">{action}</td></tr>')
    ui.raw('<div class="lp-tablewrap"><table class="lp-table"><thead><tr><th scope="col">File</th>'
           '<th scope="col" class="c-kind">Type</th><th scope="col" class="c-about">Contents</th>'
           '<th scope="col" class="c-size num">Size</th>'
           '<th scope="col" class="lp-acts"><span class="lp-faint">Actions</span></th></tr></thead>'
           f"<tbody>{rows}</tbody></table></div>", key="eval_files")
