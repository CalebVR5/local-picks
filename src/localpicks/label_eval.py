"""Scores zero-shot tags and LLM enrichment against the hand labels.

Zero-shot: precision@3 per category, the share of the three highest-scoring
labels (by library z-score) that the listener also chose. The baseline is the
three labels most often chosen by hand, counted leave-one-out so a track's own
labels never pick its baseline. Style has one hand label, so its precision@3
is at most 1/3; hit@3 (the hand label is among the three) is reported too.

LLM: for moods and instrumentation, micro precision and recall over label
sets; for energy and style, accuracy. A field the listener marked unknown is
not scored. An invalid answer or an `unknown` value predicts nothing, so it
lowers recall (and accuracy) but not precision. Coverage is the share of
scored tracks with any prediction for the field.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from localpicks.enrich import UNKNOWN, Outcome
from localpicks.hand_labels import HandLabel
from localpicks.zero_shot import Scores, display

K = 3
# Hand-label field <- zero-shot category.
ZERO_SHOT_FIELDS = {"mood": "moods", "style": "style", "instrument": "instrumentation"}
SET_FIELDS = ("moods", "instrumentation")
SINGLE_FIELDS = ("energy", "style")


def _hand(label: HandLabel, field: str) -> set[str]:
    value = getattr(label, field)
    values = {value} if isinstance(value, str) else set(value)
    return set() if values == {UNKNOWN} else values


@dataclass(frozen=True)
class ZeroShotRow:
    category: str
    tracks: int
    precision: float
    hit: float
    baseline_precision: float
    baseline_hit: float


def zero_shot(labels: dict[int, HandLabel], scores: Scores) -> list[ZeroShotRow]:
    rows = []
    index = {t: i for i, t in enumerate(scores.track_ids)}
    categories = np.array(scores.categories)
    z = scores.z
    for category, field in ZERO_SHOT_FIELDS.items():
        columns = np.flatnonzero(categories == category)
        truth = {t: _hand(lab, field) for t, lab in labels.items() if t in index}
        truth = {t: v for t, v in truth.items() if v}
        totals = Counter(v for values in truth.values() for v in values)
        p = h = bp = bh = 0.0
        for tid, wanted in truth.items():
            row = z[index[tid], columns]
            top = {display(scores.labels[c]) for c in columns[np.argsort(-row)][:K]}
            others = totals - Counter(wanted)
            base = {v for v, _ in sorted(others.items(), key=lambda kv: (-kv[1], kv[0]))[:K]}
            p += len(top & wanted) / K
            h += bool(top & wanted)
            bp += len(base & wanted) / K
            bh += bool(base & wanted)
        n = len(truth) or 1
        rows.append(ZeroShotRow(category, len(truth), p / n, h / n, bp / n, bh / n))
    return rows


@dataclass(frozen=True)
class FieldRow:
    run: str
    field: str
    tracks: int
    precision: float | None  # set fields only
    recall: float | None  # set fields only
    accuracy: float | None  # single fields only
    coverage: float


def _predicted(outcome: Outcome | None, field: str) -> set[str]:
    if outcome is None or not outcome.valid:
        return set()
    value = outcome.result[field]["value"]
    values = {value} if isinstance(value, str) else set(value)
    return set() if values == {UNKNOWN} else values


def enrichment(run: str, labels: dict[int, HandLabel], outcomes: list[Outcome]) -> list[FieldRow]:
    by_track = {o.track_id: o for o in outcomes}
    rows = []
    for field in (*SET_FIELDS, *SINGLE_FIELDS):
        truth = {t: _hand(lab, field) for t, lab in labels.items()}
        truth = {t: v for t, v in truth.items() if v}
        hits = predicted = wanted = covered = correct = 0
        for tid, want in truth.items():
            got = _predicted(by_track.get(tid), field)
            covered += bool(got)
            hits += len(got & want)
            predicted += len(got)
            wanted += len(want)
            correct += got == want
        n = len(truth)
        if field in SET_FIELDS:
            rows.append(FieldRow(run, field, n, hits / predicted if predicted else 0.0,
                                 hits / wanted if wanted else 0.0, None, covered / n if n else 0.0))  # fmt: skip
        else:
            rows.append(FieldRow(run, field, n, None, None, correct / n if n else 0.0,
                                 covered / n if n else 0.0))  # fmt: skip
    return rows


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def write_csv(zs: list[ZeroShotRow], fields: list[FieldRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["component", "run", "field", "tracks", "precision", "recall",
                         "accuracy", "hit_at_3", "coverage"])  # fmt: skip
        for r in zs:
            writer.writerow(["zero_shot", "CLAP top-3", ZERO_SHOT_FIELDS[r.category], r.tracks,
                             _fmt(r.precision), "", "", _fmt(r.hit), ""])  # fmt: skip
            writer.writerow(["zero_shot", "most common 3", ZERO_SHOT_FIELDS[r.category], r.tracks,
                             _fmt(r.baseline_precision), "", "", _fmt(r.baseline_hit), ""])  # fmt: skip
        for r in fields:
            writer.writerow(["enrichment", r.run, r.field, r.tracks, _fmt(r.precision),
                             _fmt(r.recall), _fmt(r.accuracy), "", _fmt(r.coverage)])  # fmt: skip


def plot(fields: list[FieldRow], path: Path) -> None:
    """Grouped bars: one group per field, one bar per run. Set fields show F1
    so every bar is one number on the same 0-1 scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = list(dict.fromkeys(r.run for r in fields))
    names = list(dict.fromkeys(r.field for r in fields))

    def score(r: FieldRow) -> float:
        if r.accuracy is not None:
            return r.accuracy
        p, q = r.precision or 0.0, r.recall or 0.0
        return 2 * p * q / (p + q) if p + q else 0.0

    value = {(r.run, r.field): score(r) for r in fields}
    figure, axis = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(runs)
    for i, run in enumerate(runs):
        xs = [n + (i - (len(runs) - 1) / 2) * width for n in range(len(names))]
        axis.bar(xs, [value[(run, f)] for f in names], width, label=run)
    axis.set_xticks(range(len(names)),
                    [f"{f}\n({'F1' if f in SET_FIELDS else 'accuracy'})" for f in names])  # fmt: skip
    axis.set_ylim(0, 1)
    axis.set_ylabel("score against hand labels")
    axis.set_title(f"LLM enrichment accuracy by field ({fields[0].tracks} hand-labelled tracks)")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
