import json

import pytest

from localpicks.llm import LLMOutputError, run_smoke_test

VALID = json.dumps(
    {
        "moods": ["tense"],
        "energy": "high",
        "composer": "unknown",
        "evidence_ids": ["e1", "e2"],
        "confidence": 0.8,
    }
)


def scripted(*replies):
    remaining = list(replies)
    return lambda messages, schema: remaining.pop(0)


def test_valid_output_passes_first_time():
    report = run_smoke_test(scripted(VALID))

    assert report.attempts == 1
    assert report.result.composer == "unknown"


def test_invalid_output_is_retried_once():
    assert run_smoke_test(scripted("not json", VALID)).attempts == 2


def test_uncited_evidence_id_is_invalid():
    bad = json.dumps({**json.loads(VALID), "evidence_ids": ["e9"]})

    with pytest.raises(LLMOutputError):
        run_smoke_test(scripted(bad, bad))
