import numpy as np
import pytest

from localpicks import label_eval
from localpicks.enrich import Outcome
from localpicks.hand_labels import HandLabel
from localpicks.zero_shot import Scores

LABELS = {
    1: HandLabel(1, ("calm", "dreamy"), "low", "ambient", ("piano",)),
    2: HandLabel(2, ("calm",), "high", "rock", ("unknown",)),
    3: HandLabel(3, ("tense",), "high", "rock", ("drum kit",)),
}


def scores():
    labels = ["calm", "dreamy", "tense", "happy", "ambient", "rock", "jazz", "pop",
              "piano", "drum_kit", "flute", "organ"]  # fmt: skip
    categories = ["mood"] * 4 + ["style"] * 4 + ["instrument"] * 4
    raw = np.zeros((3, 12))
    raw[0, [0, 1, 4, 8]] = 1  # track 1: calm, dreamy, ambient, piano score highest
    raw[1, [3, 5]] = 1
    raw[2, [2, 5, 9]] = 1
    raw += np.arange(12)[::-1] * 1e-3  # break ties by column order
    return Scores("v", [1, 2, 3], categories, labels, raw)


def test_zero_shot_scores_top_three_against_a_leave_one_out_baseline():
    rows = {r.category: r for r in label_eval.zero_shot(LABELS, scores())}

    assert rows["mood"].tracks == 3
    assert rows["style"].hit == pytest.approx(1.0)
    # Instrumentation marked unknown on track 2 is not scored.
    assert rows["instrument"].tracks == 2


def outcome(tid, moods=("calm",), energy="low", style="ambient", instruments=("piano",)):
    def entry(v):
        return {"evidence_ids": ["e1"], "value": v, "confidence": 0.5}

    result = {"moods": entry(list(moods)), "energy": entry(energy), "style": entry(style),
              "instrumentation": entry(list(instruments)), "description": entry("x")}  # fmt: skip
    return Outcome(tid, "m", "v", "f", [], [{"raw": "", "error": None}], result)


def test_enrichment_precision_recall_and_accuracy():
    outcomes = [outcome(1), outcome(2, moods=["unknown"], energy="high", style="rock")]

    rows = {r.field: r for r in label_eval.enrichment("run", LABELS, outcomes)}

    # moods: track 1 calm (1 hit of 2 wanted), track 2 unknown, track 3 no answer.
    assert (rows["moods"].precision, rows["moods"].recall) == (1.0, 0.25)
    assert rows["moods"].coverage == pytest.approx(1 / 3)
    assert rows["energy"].accuracy == pytest.approx(2 / 3)
    assert rows["instrumentation"].tracks == 2


def test_plot_writes_a_png(tmp_path):
    rows = label_eval.enrichment("run", LABELS, [outcome(1)])

    label_eval.plot(rows, tmp_path / "g.png")

    assert (tmp_path / "g.png").stat().st_size > 1000
