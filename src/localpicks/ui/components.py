"""Reusable pieces of the LocalPicks UI.

Three animated components run their own JavaScript (pipeline console, picks
list, library map). The rest are small HTML builders styled by theme.py.
Only values from our own database or sample module reach these builders, and
all text is escaped before it is placed in HTML.
"""

from __future__ import annotations

from html import escape

import streamlit as st

# --------------------------------------------------------------------------
# HTML builders
# --------------------------------------------------------------------------


def page_head(title: str, lead: str, sample: bool = False,
              facts: list[tuple[float, str]] | None = None) -> None:
    """Page title and one-line lead, with a few live counts on the right."""
    words = "".join(f'<span style="--i:{i}">{escape(w)}&nbsp;</span>'
                    for i, w in enumerate(title.split()))
    aside = "".join(f'<div class="lp-fact"><b>{count(v, i)}</b><span>{escape(label)}</span></div>'
                    for i, (v, label) in enumerate(facts or []))
    if sample:
        aside += '<div class="lp-sample">Showing sample data</div>'
    st.html(f'<div class="lp-head"><div><h1 aria-label="{escape(title)}">{words}</h1>'
            f'<p>{escape(lead)}</p></div><div class="lp-aside">{aside}</div></div>')


def heading(text: str, sub: str = "") -> None:
    sub_html = f'<p class="lp-sub">{escape(sub)}</p>' if sub else ""
    st.html(f'<h2 class="lp-h2">{escape(text)}</h2>{sub_html}')


def count(value: float, i: int = 0) -> str:
    """A number that counts up when it first appears. Values below 1 show two decimals."""
    if 0 < value < 1:
        return (f'<span class="lp-count dec" style="--to:{round(value * 100)};--i:{i}" '
                f'role="img" aria-label="{value:.2f}"></span>')
    return (f'<span class="lp-count" style="--to:{round(value)};--i:{i}" '
            f'role="img" aria-label="{round(value)}"></span>')


def stats(items: list[tuple[float, str]], hot: int | None = None) -> None:
    cells = "".join(
        f'<div class="lp-stat{" hot" if i == hot else ""}" style="--i:{i}">'
        f"<b>{count(v, i)}</b><span>{escape(label)}</span></div>"
        for i, (v, label) in enumerate(items))
    st.html(f'<div class="lp-stats">{cells}</div>')


def cover(track_id: int, color: str) -> str:
    """A generated record sleeve. Stands in until embedded artwork is read."""
    return (f'<div class="lp-cover" style="--c:{color};--a:{track_id * 47 % 360};'
            f'--px:{28 + track_id * 13 % 46}%;--py:{26 + track_id * 29 % 48}%">'
            '<div class="disc"></div><div class="sleeve"></div></div>')


def chip(text: str, color: str | None = None, soft: bool = False) -> str:
    cls = "lp-chip" + (" dot" if color else "") + (" soft" if soft else "")
    style = f' style="--c:{color}"' if color else ""
    return f'<span class="{cls}"{style}>{escape(text)}</span>'


def duration(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


_LIVE_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector(':scope > .lp-live');
  if (!root) { root = document.createElement('div'); root.className = 'lp-live'; parentElement.appendChild(root); }
  if (root._html !== data) { root._html = data; root.innerHTML = data; }
  root._n = root._n || 0;
  root.onclick = (e) => {
    const el = e.target.closest('[data-act]');
    if (!el || !root.contains(el)) return;
    root._n += 1;
    setTriggerValue('act', { act: el.dataset.act, id: el.dataset.id ?? null, n: root._n });
  };
}
"""

_live = st.components.v2.component("lp_live", js=_LIVE_JS, isolate_styles=False)


def interactive(html: str, key: str) -> dict | None:
    """Place HTML that st.html would strip (inline SVG, buttons) and report clicks.

    A click on any element with a `data-act` attribute returns
    {"act": ..., "id": its data-id or None} for that script run.
    Only pass markup built in this package with every value escaped.
    """
    return _live(key=key, data=html, on_act_change=lambda: None).act


def raw(html: str, key: str) -> None:
    """Place HTML that st.html would strip, with nothing to click."""
    interactive(html, key)


# --------------------------------------------------------------------------
# Pipeline console: turntable progress, stage list and spectrum
# --------------------------------------------------------------------------

_PIPELINE_JS = r"""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const R = 100, C = 2 * Math.PI * R;
  let root = parentElement.querySelector('.lp-pipe');
  if (!root) {
    root = document.createElement('div');
    root.className = 'lp-pipe';
    root.innerHTML = `
      <div class="lp-deck">
        <div class="lp-platter">
          <svg viewBox="0 0 208 208"><circle class="track" cx="104" cy="104" r="${R}"/>
            <circle class="prog" cx="104" cy="104" r="${R}" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg>
          <div class="lp-record"></div><div class="lp-arm"><i></i></div>
        </div>
        <div class="lp-readout" aria-live="polite"><b></b><span></span><em></em></div>
      </div>
      <div class="lp-stages"><div class="rows"></div><canvas class="lp-spectrum" aria-hidden="true"></canvas></div>`;
    parentElement.appendChild(root);
  }
  const S = root._s || (root._s = { run: null, start: 0, finished: null });
  const rows = root.querySelector('.rows');
  const sig = data.stages.map((s) => s.name).join('|');
  if (root._sig !== sig) {
    root._sig = sig;
    rows.innerHTML = data.stages.map((s) => `
      <div class="lp-stage" data-s="idle"><div class="pip"></div>
        <div class="nm">${esc(s.name)}<small>${esc(s.note)}</small></div><div class="ct"></div>
        <div class="bar"><i></i></div></div>`).join('');
  }
  const stageEls = [...rows.children];
  const prog = root.querySelector('.prog'), arm = root.querySelector('.lp-arm');
  const [big, sub, tick] = root.querySelector('.lp-readout').children;
  const canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  const total = data.stages.reduce((a, s) => a + s.weight, 0);
  const fmt = (n) => n.toLocaleString('en-US');

  function spectrum(now, level) {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const n = Math.max(24, Math.floor(w / 11)), bw = w / n;
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(255,208,138,.95)'); grad.addColorStop(1, 'rgba(242,165,60,.08)');
    ctx.fillStyle = grad;
    for (let i = 0; i < n; i++) {
      const t = now / 1000, x = i / n;
      const v = 0.5 + 0.28 * Math.sin(t * 5.1 + i * 0.55) + 0.22 * Math.sin(t * 8.7 - i * 1.3) + 0.18 * Math.sin(t * 2.3 + i * 0.21);
      const env = 0.35 + 0.65 * Math.sin(Math.PI * x) ** 0.7;
      const bh = Math.max(2, h * (0.06 + level * env * Math.max(0, Math.min(1, v)) * 0.9));
      ctx.beginPath(); ctx.roundRect(i * bw + 1.5, h - bh, bw - 3, bh, 2); ctx.fill();
    }
  }

  function paint(p, now, state) {
    root.dataset.state = state;
    prog.style.strokeDashoffset = C * (1 - p);
    arm.style.setProperty('--arm', state === 'running' ? `${5 + p * 21}deg` : '-24deg');
    let acc = 0;
    data.stages.forEach((s, i) => {
      const from = acc / total; acc += s.weight; const to = acc / total;
      const sp = Math.max(0, Math.min(1, (p - from) / (to - from)));
      const el = stageEls[i];
      el.dataset.s = sp >= 1 ? 'ok' : sp > 0 ? 'on' : 'idle';
      el.querySelector('.bar i').style.setProperty('--p', sp);
      el.querySelector('.ct').textContent = sp > 0 ? `${fmt(Math.round(sp * data.total))} of ${fmt(data.total)}` : '';
    });
    if (state === 'running') {
      big.textContent = `${Math.round(p * 100)}%`;
      sub.textContent = data.running_text;
      tick.textContent = data.files && data.files.length ? data.files[Math.floor(now / 160) % data.files.length] : '';
    } else {
      big.textContent = state === 'done' ? data.done_title : data.idle_title;
      sub.textContent = state === 'done' ? data.done_text : data.idle_text;
      tick.textContent = '';
    }
  }

  let raf = 0;
  function frame(now) {
    const p = Math.min(1, (now - S.start) / data.duration_ms);
    const eased = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
    paint(eased, now, 'running');
    spectrum(now, 1);
    if (p < 1) { raf = requestAnimationFrame(frame); return; }
    S.finished = S.run;
    paint(1, now, 'done');
    spectrum(0, 0);
    setTriggerValue('done', S.run);
  }

  const pending = data.run > 0 && data.run !== data.completed && S.finished !== data.run;
  if (pending) {
    if (S.run !== data.run) { S.run = data.run; S.start = performance.now(); }
    raf = requestAnimationFrame(frame);
  } else {
    const done = data.completed > 0 && data.completed === data.run;
    paint(done ? 1 : 0, 0, done ? 'done' : 'idle');
    requestAnimationFrame(() => spectrum(0, 0));
  }
  return () => cancelAnimationFrame(raf);
}
"""

_pipeline = st.components.v2.component("lp_pipeline", js=_PIPELINE_JS, isolate_styles=False)


def pipeline(*, key: str, run: int, completed: int, stages: list[dict], total: int,
             idle: tuple[str, str], running_text: str, done: tuple[str, str],
             files: list[str] | None = None, duration_ms: int = 9000) -> bool:
    """Show a run's progress. Returns True on the script run in which it finishes.

    `run` is a counter the caller bumps to start a run and `completed` is the
    last run known to have finished. Progress is simulated for now; a real
    backend can drive the same display by passing its own stage progress.
    """
    result = _pipeline(
        key=key,
        data={"run": run, "completed": completed, "stages": stages, "total": total,
              "idle_title": idle[0], "idle_text": idle[1], "running_text": running_text,
              "done_title": done[0], "done_text": done[1], "files": files or [],
              "duration_ms": duration_ms},
        on_done_change=lambda: None,
    )
    return bool(result.done) and result.done == run


# --------------------------------------------------------------------------
# Picks list: ranked cards with match ring, reasons, preview and stars
# --------------------------------------------------------------------------

_PICKS_JS = r"""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.5l2.9 6.1 6.6.9-4.8 4.6 1.2 6.6L12 17.5 6.1 20.7l1.2-6.6L2.5 9.5l6.6-.9z"/></svg>';
  let root = parentElement.querySelector('.lp-picks');
  if (!root) { root = document.createElement('div'); root.className = 'lp-picks'; root._sid = Math.random().toString(36).slice(2); parentElement.appendChild(root); }

  // Events go out through one trigger, batched per tick (stopping one clip and starting another).
  const send = (evt) => {
    (root._out = root._out || []).push(evt);
    if (root._flush) return;
    root._flush = true;
    queueMicrotask(() => { root._flush = false; root._n = (root._n || 0) + 1; setTriggerValue('evt', { sid: root._sid, n: root._n, events: root._out }); root._out = []; });
  };
  const stop = (ended = false) => {
    const a = root._audio;
    if (a && root._playing != null && root._started) {
      const len = isFinite(a.duration) && a.duration > 0 ? a.duration : 30;
      send({ type: 'listen', track_id: root._playing, heard: ended ? len : Math.max(root._heard || 0, a.currentTime || 0),
             clip_seconds: len, skipped: !ended, request: root._playReq });
    }
    root.querySelectorAll('.lp-pick.playing, .lp-pick.loading').forEach((c) => c.classList.remove('playing', 'loading'));
    if (a) { a.onended = a.ontimeupdate = null; a.pause(); }
    root._audio = null; root._playing = null; root._want = null; root._started = false; root._heard = 0;
  };
  const start = (id, uri) => {
    const card = root.querySelector(`.lp-pick[data-id="${id}"]`);
    if (!card) return;
    const a = new Audio(uri);
    root._audio = a; root._playing = id; root._want = null; root._heard = 0; root._playReq = data.request;
    card.classList.add('loading');
    a.onplaying = () => {
      root._started = true;
      card.classList.remove('loading');
      card.style.setProperty('--len', `${isFinite(a.duration) ? a.duration : 30}s`);
      card.classList.add('playing');
    };
    a.ontimeupdate = () => { root._heard = Math.max(root._heard || 0, a.currentTime); };
    a.onended = () => stop(true);
    a.play().catch(() => stop());
  };

  if (root._req !== data.request) {
    if (root._req !== undefined) {
      const seed = document.querySelector('.lp-seed');
      if (seed) seed.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    root._req = data.request;
    stop();
    root.innerHTML = data.picks.map((p, i) => {
      const id = p.track_id, rated = data.ratings[id] || 0;
      const bars = p.waveform.map((h, k) => `<i style="--h:${h};--k:${k}"></i>`).join('');
      const reasons = p.reasons.map((r, j) => {
        const twin = r.kind === 'tempo' ? `<div class="lp-twin"><i style="--w:${r.b / r.max}"></i><i style="--w:${r.a / r.max}"></i></div>` : '';
        return `<div class="lp-reason" style="--j:${j}">${twin}<b>${esc(r.label)}</b><span>${esc(r.detail)}</span></div>`;
      }).join('');
      const stars = [1, 2, 3, 4, 5].map((n) => `<button type="button" data-star="${n}" class="${n <= rated ? 'lit' : ''}" aria-label="Rate ${n} star${n > 1 ? 's' : ''}" aria-pressed="${n === rated}">${STAR}</button>`).join('');
      const pct = Math.round(p.score * 100);
      return `<article class="lp-pick" data-id="${id}" style="--i:${i};--c:${p.color};--score:${p.score}">
        <div class="lp-rank">${i + 1}</div>
        <div class="lp-cover" style="--c:${p.color};--a:${id * 47 % 360};--px:${28 + id * 13 % 46}%;--py:${26 + id * 29 % 48}%"><div class="disc"></div><div class="sleeve"></div></div>
        <div class="lp-pick-ttl"><b>${esc(p.title)}</b><span>${esc(p.byline)}</span></div>
        <div class="lp-prev"><button type="button" class="lp-play" aria-label="Play preview of ${esc(p.title)}" title="Play a 30-second preview"></button>
          <div class="lp-wave" aria-hidden="true"><div class="cold">${bars}</div><div class="hot">${bars}</div></div></div>
        <div class="lp-stars" role="group" aria-label="Rate ${esc(p.title)}">${stars}</div>
        <div class="lp-match" title="Match with your seed song"><svg viewBox="0 0 62 62"><circle class="t" cx="31" cy="31" r="26"/><circle class="p" cx="31" cy="31" r="26"/></svg>
          <b><span class="lp-count" style="--to:${pct}" role="img" aria-label="${pct}% match"></span></b></div>
        <div class="lp-reasons">${reasons}<button type="button" class="lp-more" data-more="${id}">More like this</button></div>
        </article>`;
    }).join('');
  }

  root.onclick = (e) => {
    const card = e.target.closest('.lp-pick');
    if (!card) return;
    const pick = data.picks.find((p) => String(p.track_id) === card.dataset.id);
    if (e.target.closest('[data-more]')) { setTriggerValue('more', { track_id: pick.track_id, request: data.request }); return; }
    const star = e.target.closest('[data-star]');
    if (star) {
      const n = Number(star.dataset.star), wrap = star.parentElement;
      [...wrap.querySelectorAll('button')].forEach((b, k) => {
        b.classList.remove('pop'); void b.offsetWidth;
        b.classList.toggle('lit', k < n);
        b.setAttribute('aria-pressed', String(k + 1 === n));
        if (k < n) { b.style.setProperty('--n', k); b.classList.add('pop'); }
      });
      for (let k = 0; k < 9; k++) {
        const s = document.createElement('span'), ang = (k / 9) * Math.PI * 2;
        s.className = 'lp-spark';
        s.style.left = `${star.offsetLeft + star.offsetWidth / 2}px`;
        s.style.setProperty('--dx', `${Math.cos(ang) * 30}px`);
        s.style.setProperty('--dy', `${Math.sin(ang) * 30}px`);
        wrap.appendChild(s);
        setTimeout(() => s.remove(), 720);
      }
      setTriggerValue('rated', { track_id: pick.track_id, stars: n, request: data.request });
      return;
    }
    if (e.target.closest('.lp-play')) {
      const id = pick.track_id;
      const was = root._playing === id || root._want === id;
      stop();
      if (was) return;
      if (data.clips[id]) { start(id, data.clips[id]); return; }
      root._want = id;
      card.classList.add('loading');
      send({ type: 'play', track_id: id, request: data.request });
    }
  };
  // A clip asked for on the last click has arrived: play it.
  if (root._want != null && data.clips[root._want]) start(root._want, data.clips[root._want]);
  else if (root._want != null && data.clip_errors[root._want]) {
    root.querySelectorAll('.lp-pick.loading').forEach((c) => c.classList.remove('loading'));
    root._want = null;
  }
  // Stop the clip when the page is left (the element leaves the document).
  return () => setTimeout(() => { if (!root.isConnected) stop(); }, 0);
}
"""

_picks = st.components.v2.component("lp_picks", js=_PICKS_JS, isolate_styles=False)


def picks(*, key: str, request: int, items: list[dict], ratings: dict[int, int],
          clips: dict[int, str] | None = None,
          clip_errors: dict[int, str] | None = None) -> tuple[dict | None, dict | None, dict | None]:
    """Show ranked picks. Returns (rated, more, evt) for this script run.

    `rated` is {"track_id", "stars", "request"} when a pick is rated and
    `more` is {"track_id", "request"} when "More like this" is clicked.
    `evt` is {"n", "events"}: "play" asks for a pick's clip (pass it back in
    `clips`, as a data URI, or the reason it failed in `clip_errors`); "listen"
    reports a preview that stopped, with seconds heard and whether it was cut short.
    """
    result = _picks(
        key=key,
        data={"request": request, "picks": items, "ratings": {str(k): v for k, v in ratings.items()},
              "clips": {str(k): v for k, v in (clips or {}).items()},
              "clip_errors": {str(k): v for k, v in (clip_errors or {}).items()}},
        on_rated_change=lambda: None,
        on_more_change=lambda: None,
        on_evt_change=lambda: None,
    )
    return result.rated, result.more, result.evt


# --------------------------------------------------------------------------
# Library map: animated scatter on a canvas
# --------------------------------------------------------------------------

_MAP_JS = r"""
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  let root = parentElement.querySelector('.lp-map');
  if (!root) {
    root = document.createElement('div');
    root.className = 'lp-map';
    root.innerHTML = '<canvas role="img" aria-label="Scatter plot of the library. Each dot is a track, placed near tracks that sound alike."></canvas><div class="lp-tip"></div><div class="lp-legend"></div>';
    parentElement.appendChild(root);
  }
  const canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  const tip = root.querySelector('.lp-tip'), legend = root.querySelector('.lp-legend');
  const M = root._m || (root._m = { born: performance.now(), sel: null, selAt: 0, hover: null, hoverGroup: null, pin: null, labelA: 0, clicks: 0 });
  const family = getComputedStyle(root).fontFamily;

  if (M.count !== data.points.length) {
    M.count = data.points.length;
    const xs = data.points.map((p) => p.x), ys = data.points.map((p) => p.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    M.pts = data.points.map((p) => {
      const u = (p.x - x0) / (x1 - x0), v = 1 - (p.y - y0) / (y1 - y0);
      return { ...p, u, v, delay: Math.hypot(u - 0.5, v - 0.5) * 1100 + Math.random() * 160, ph: Math.random() * 6.28,
               cc: rgb(p.c), cs: rgb(p.s), cur: rgb(p.c), al: 0, rr: 0 };
    });
    M.byId = new Map(M.pts.map((p) => [p.id, p]));
    const groups = {};
    M.pts.forEach((p) => { if (p.g !== 'Unclustered') (groups[p.g] = groups[p.g] || []).push(p); });
    M.labels = Object.entries(groups).map(([name, ps]) => ({ name, u: ps.reduce((a, p) => a + p.u, 0) / ps.length, v: Math.min(...ps.map((p) => p.v)) }));
  }
  if (M.rev !== data.rev) { M.rev = data.rev; M.sel = data.selected; M.selAt = performance.now(); }
  if (M.mode !== data.mode) {
    M.mode = data.mode; M.pin = null; M.hoverGroup = null;
    legend.innerHTML = data.legend[data.mode].map(([name, color], i) => `<button type="button" data-g="${esc(name)}" style="--c:${color};--i:${i}" aria-pressed="false">${esc(name)}</button>`).join('');
  }
  const groupOf = (p) => (M.mode === 'cluster' ? p.g : p.k);
  legend.onmouseover = (e) => { const b = e.target.closest('button'); M.hoverGroup = b ? b.dataset.g : null; };
  legend.onmouseleave = () => { M.hoverGroup = null; };
  legend.onclick = (e) => {
    const b = e.target.closest('button'); if (!b) return;
    M.pin = M.pin === b.dataset.g ? null : b.dataset.g;
    legend.querySelectorAll('button').forEach((x) => { const on = x.dataset.g === M.pin; x.setAttribute('aria-pressed', String(on)); x.style.background = on ? 'var(--panel-2)' : ''; x.style.color = on ? 'var(--paper)' : ''; });
  };

  const PAD = 54;
  const pos = (p, w, h) => [PAD + p.u * (w - PAD * 2), PAD + p.v * (h - PAD * 2)];
  const back = (t) => { const c = 1.9; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); };

  const hit = (e) => {
    const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 16;
    for (const p of M.pts) { const d = Math.hypot(p.px - mx, p.py - my); if (d < bd) { bd = d; best = p; } }
    return best;
  };
  canvas.onmousemove = (e) => {
    const best = hit(e);
    M.hover = best;
    canvas.style.cursor = best ? 'pointer' : 'default';
    if (best) {
      tip.innerHTML = `<b>${esc(best.t)}</b><span>${esc(M.mode === 'cluster' ? best.g : best.k)}</span>`;
      tip.style.left = `${best.px}px`; tip.style.top = `${best.py}px`; tip.style.opacity = 1;
    } else tip.style.opacity = 0;
  };
  canvas.onmouseleave = () => { M.hover = null; tip.style.opacity = 0; };
  canvas.onclick = (e) => {
    const best = hit(e);
    M.sel = best ? best.id : null; M.selAt = performance.now(); M.clicks += 1;
    setStateValue('selected', { id: M.sel, n: M.clicks });
  };

  let raf = 0;
  function frame(now) {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const t = reduce ? 1e6 : now - M.born;
    const sel = M.sel != null ? M.byId.get(M.sel) : null;
    const near = sel ? new Set(sel.n) : null;
    const group = M.hoverGroup || M.pin;

    // faint rings behind everything, like the grooves of a record
    ctx.strokeStyle = 'rgba(163,181,178,.05)'; ctx.lineWidth = 1;
    for (let r = 90; r < Math.max(w, h); r += 90) { ctx.beginPath(); ctx.arc(w / 2, h / 2, r, 0, 6.2832); ctx.stroke(); }

    for (const p of M.pts) {
      const [tx, ty] = pos(p, w, h);
      const k = Math.max(0, Math.min(1, (t - p.delay) / 900)), e = k <= 0 ? 0 : back(k);
      p.px = w / 2 + (tx - w / 2) * e; p.py = h / 2 + (ty - h / 2) * e;
      const target = M.mode === 'cluster' ? p.cc : p.cs;
      for (let i = 0; i < 3; i++) p.cur[i] += (target[i] - p.cur[i]) * 0.09;
      const isSel = sel && p.id === sel.id, isNear = near && near.has(p.id);
      let al = k <= 0 ? 0 : 0.9;
      if (sel && !isSel && !isNear) al = 0.16;
      if (group && groupOf(p) !== group) al = Math.min(al, 0.1);
      p.al += (al - p.al) * 0.14;
      const base = isSel ? 8 : isNear ? 5.6 : p === M.hover ? 7 : 3.5;
      p.rr += (base - p.rr) * 0.2;
    }

    if (sel) {
      const since = now - M.selAt;
      sel.n.forEach((id, i) => {
        const q = M.byId.get(id); if (!q) return;
        const g = Math.max(0, Math.min(1, (since - i * 70) / 420)), eg = 1 - Math.pow(1 - g, 3);
        ctx.strokeStyle = `rgba(255,208,138,${0.55 * g})`; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(sel.px, sel.py); ctx.lineTo(sel.px + (q.px - sel.px) * eg, sel.py + (q.py - sel.py) * eg); ctx.stroke();
      });
      // two rings ripple out once when a track is selected, then stop
      for (let i = 0; i < 2 && !reduce; i++) {
        const ph = since / 1400 - i * 0.35;
        if (ph < 0 || ph > 1) continue;
        ctx.strokeStyle = `rgba(242,165,60,${0.7 * (1 - ph)})`; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(sel.px, sel.py, 10 + ph * 30, 0, 6.2832); ctx.stroke();
      }
    }

    for (const p of M.pts) {
      if (p.al < 0.01) continue;
      const c = `${p.cur[0] | 0},${p.cur[1] | 0},${p.cur[2] | 0}`;
      ctx.fillStyle = `rgba(${c},${p.al * 0.16})`;
      ctx.beginPath(); ctx.arc(p.px, p.py, p.rr * 2.7, 0, 6.2832); ctx.fill();
      ctx.fillStyle = `rgba(${c},${p.al})`;
      ctx.beginPath(); ctx.arc(p.px, p.py, p.rr, 0, 6.2832); ctx.fill();
    }
    if (sel) { ctx.strokeStyle = '#f1e9da'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sel.px, sel.py, sel.rr + 3, 0, 6.2832); ctx.stroke(); }

    const wantLabel = M.mode === 'cluster' && !sel && t > 1500 ? 0.8 : 0;
    M.labelA += (wantLabel - M.labelA) * 0.08;
    if (M.labelA > 0.02) {
      ctx.font = `600 13px ${family}`; ctx.textAlign = 'center'; ctx.lineJoin = 'round';
      for (const l of M.labels) {
        const x = PAD + l.u * (w - PAD * 2), y = PAD + l.v * (h - PAD * 2) - 14;
        const a = M.labelA * (group && group !== l.name ? 0.25 : 1);
        ctx.strokeStyle = `rgba(11,20,23,${a})`; ctx.lineWidth = 4; ctx.strokeText(l.name, x, y);
        ctx.fillStyle = `rgba(241,233,218,${a})`; ctx.fillText(l.name, x, y);
      }
    }
    raf = requestAnimationFrame(frame);
  }
  raf = requestAnimationFrame(frame);
  return () => cancelAnimationFrame(raf);
}
"""

_map = st.components.v2.component("lp_map", js=_MAP_JS, isolate_styles=False)


def library_map(*, key: str, points: list[dict], mode: str, legend: dict,
                selected: int | None, rev: int) -> dict | None:
    """Show the scatter. Returns the latest click as {"id": track_id or None, "n": click count}.

    Bump `rev` to make the map adopt `selected` from Python (for example when
    the user picks a track from a search box).
    """
    result = _map(
        key=key,
        data={"points": points, "mode": mode, "legend": legend, "selected": selected, "rev": rev},
        on_selected_change=lambda: None,
    )
    return result.selected


# --------------------------------------------------------------------------
# Player: now playing, progress, skip, stars and the queue
# --------------------------------------------------------------------------

_PLAYER_JS = r"""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.5l2.9 6.1 6.6.9-4.8 4.6 1.2 6.6L12 17.5 6.1 20.7l1.2-6.6L2.5 9.5l6.6-.9z"/></svg>';
  const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  let root = parentElement.querySelector(':scope > .lp-player');
  if (!root) {
    root = document.createElement('div');
    root.className = 'lp-player';
    parentElement.appendChild(root);
    root._n = 0;
    root._sid = Math.random().toString(36).slice(2);
    root._audio = new Audio();
    root._audio.preload = 'auto';
  }
  const audio = root._audio;
  // Events go out through one trigger, batched per tick, so two at once never clobber each other.
  const send = (evt) => {
    (root._out = root._out || []).push(evt);
    if (root._flush) return;
    root._flush = true;
    queueMicrotask(() => { root._flush = false; root._n += 1; setTriggerValue('evt', { sid: root._sid, n: root._n, events: root._out }); root._out = []; });
  };
  const heard = () => Math.max(root._heard || 0, audio.currentTime || 0);
  const clipLen = () => (isFinite(audio.duration) && audio.duration > 0 ? audio.duration : data.clip_seconds);

  const t = data.track;
  const sig = `${data.qid}|${data.stars}|${data.queue.map((q) => q.qid + q.state).join(',')}|${data.error || ''}|${data.clip ? 1 : 0}`;
  if (root._sig !== sig) {
    root._sig = sig;
    const stars = [1, 2, 3, 4, 5].map((n) => `<button type="button" data-star="${n}" class="${n <= data.stars ? 'lit' : ''}" aria-label="Rate ${n} star${n > 1 ? 's' : ''}" aria-pressed="${n === data.stars}">${STAR}</button>`).join('');
    const reasons = (t.reasons || []).map((r, j) => `<div class="lp-reason" style="--j:${j};--d:0ms"><b>${esc(r.label)}</b><span>${esc(r.detail)}</span></div>`).join('');
    const about = reasons ? `<div class="lp-reasons">${reasons}</div>` : (t.description ? `<p class="lp-about">${esc(t.description)}</p>` : '');
    const queue = data.queue.map((q, i) => `
      <li class="lp-q ${q.state}" style="--c:${q.color};--i:${i}">
        ${q.state === 'next' ? `<button type="button" data-jump="${q.qid}" aria-label="Play ${esc(q.title)} now">` : '<div>'}
          <span class="mark" aria-hidden="true"></span>
          <span class="tx"><b>${esc(q.title)}</b><span>${esc(q.byline)}</span></span>
          ${q.radio ? '<em>Radio</em>' : ''}${q.state === 'skipped' ? '<em class="sk">Skipped</em>' : ''}
        ${q.state === 'next' ? '</button>' : '</div>'}
      </li>`).join('');
    root.innerHTML = `
      <section class="lp-now" style="--c:${t.color}" aria-label="Now playing">
        <div class="lp-deckart"><div class="lp-cover" style="--c:${t.color};--a:${t.track_id * 47 % 360};--px:${28 + t.track_id * 13 % 46}%;--py:${26 + t.track_id * 29 % 48}%"><div class="disc"></div><div class="sleeve"></div></div></div>
        <div class="lp-nowtx">
          <span class="lp-kicker">${esc(t.kicker)}</span>
          <h3>${esc(t.title)}</h3>
          <p>${esc(t.byline)}</p>
          <div class="lp-chips">${(t.chips || []).map((c, i) => `<span class="lp-chip${i === 0 ? ' dot' : ' soft'}"${i === 0 ? ` style="--c:${t.color}"` : ''}>${esc(c)}</span>`).join('')}</div>
        </div>
        <div class="lp-transport">
          <button type="button" class="lp-bigplay" aria-label="Play" ${data.clip ? '' : 'disabled'}></button>
          <div class="lp-progress"><div class="lp-bar2" role="progressbar" aria-label="Clip progress" aria-valuemin="0" aria-valuemax="100"><i></i></div>
            <div class="lp-times"><span class="cur">0:00</span><span class="len">${fmt(data.clip_seconds)}</span></div></div>
          <button type="button" class="lp-skip" aria-label="${data.error ? 'Next track' : 'Skip to the next track'}">${data.error ? 'Next' : 'Skip'}</button>
        </div>
        ${data.error ? `<div class="lp-clipwarn" role="status">${esc(data.error)}</div>` : ''}
        <div class="lp-rate"><span>Your rating</span><div class="lp-stars" role="group" aria-label="Rate ${esc(t.title)}">${stars}</div></div>
        ${about}
      </section>
      <section class="lp-queue" aria-label="Queue"><h4>Queue</h4><ol>${queue}</ol>
        <p class="lp-qnote">When the queue runs out, radio keeps going from the last track you did not skip.</p></section>`;
  }

  const bar = root.querySelector('.lp-bar2 i'), cur = root.querySelector('.cur'), len = root.querySelector('.len');
  const btn = root.querySelector('.lp-bigplay');
  const paint = () => {
    const d = clipLen(), p = d ? Math.min(1, (audio.currentTime || 0) / d) : 0;
    bar.style.transform = `scaleX(${p})`;
    cur.textContent = fmt(audio.currentTime || 0);
    len.textContent = fmt(d);
    root.querySelector('.lp-bar2').setAttribute('aria-valuenow', String(Math.round(p * 100)));
    const playing = !audio.paused && !audio.ended;
    root.classList.toggle('playing', playing);
    btn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
  };

  if (root._qid !== data.qid) {           // a new track: load it, and play if allowed
    root._qid = data.qid;
    root._heard = 0;
    audio.pause();
    if (data.clip) {
      audio.src = data.clip;
      audio.currentTime = 0;
      if (data.autoplay) audio.play().catch(() => paint());
    } else {
      audio.removeAttribute('src');
      audio.load();
    }
  }
  audio.ontimeupdate = () => { root._heard = Math.max(root._heard || 0, audio.currentTime); paint(); };
  audio.onplay = audio.onpause = paint;
  audio.onended = () => { paint(); send({ type: 'ended', qid: root._qid, heard: clipLen(), clip_seconds: clipLen() }); };
  paint();

  root.onclick = (e) => {
    if (e.target.closest('.lp-bigplay')) {
      if (audio.paused) audio.play().then(() => send({ type: 'started', qid: root._qid })).catch(() => {});
      else audio.pause();
      return;
    }
    if (e.target.closest('.lp-skip')) {
      audio.pause();
      send({ type: 'skip', qid: root._qid, heard: heard(), clip_seconds: clipLen() });
      return;
    }
    const jump = e.target.closest('[data-jump]');
    if (jump) {
      audio.pause();
      send({ type: 'jump', qid: root._qid, target: Number(jump.dataset.jump), heard: heard(), clip_seconds: clipLen() });
      return;
    }
    const star = e.target.closest('[data-star]');
    if (star) {
      const n = Number(star.dataset.star);
      [...star.parentElement.querySelectorAll('button')].forEach((b, k) => {
        b.classList.remove('pop'); void b.offsetWidth;
        b.classList.toggle('lit', k < n);
        b.setAttribute('aria-pressed', String(k + 1 === n));
        if (k < n) { b.style.setProperty('--n', k); b.classList.add('pop'); }
      });
      send({ type: 'rate', qid: root._qid, stars: n });
    }
  };
  // Stop the clip when the page is left (the element leaves the document).
  return () => setTimeout(() => { if (!root.isConnected) audio.pause(); }, 0);
}
"""

_player = st.components.v2.component("lp_player", js=_PLAYER_JS, isolate_styles=False)


def player(*, key: str, data: dict) -> dict | None:
    """Show the player. Returns {"n", "events": [...]} on the run after an event.

    Event types: started, ended, skip, jump (with target), rate (with stars).
    ended, skip and jump carry the qid playing, seconds heard and clip length.
    """
    return _player(key=key, data=data, on_evt_change=lambda: None).evt
