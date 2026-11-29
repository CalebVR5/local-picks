import json

import pytest

from localpicks import enrich
from localpicks.db import connect, init_db
from localpicks.evidence import Item, Record

VOCAB = enrich.vocabulary()

RECORD = Record(7, "Boss Theme", [
    Item(101, "e1", "file_tag", "title: Boss Theme", None),
    Item(102, "e2", "audio_feature", "tempo: 170 BPM", 0.95),
    Item(103, "e3", "zero_shot_tag", "mood:tense", 2.1),
    Item(104, "e4", "zero_shot_tag", "style:orchestral_battle", 1.8),
    Item(105, "e5", "zero_shot_tag", "instrument:brass", 1.6),
])  # fmt: skip


def answer(**changes):
    base = {
        "moods": {"evidence_ids": ["e3"], "value": ["tense"], "confidence": 0.8},
        "energy": {"evidence_ids": ["e2"], "value": "high", "confidence": 0.7},
        "style": {"evidence_ids": ["e4"], "value": "orchestral battle", "confidence": 0.7},
        "instrumentation": {"evidence_ids": ["e5"], "value": ["brass"], "confidence": 0.6},
        "description": {
            "evidence_ids": ["e2", "e3", "e4"],
            "value": "A tense orchestral battle piece at 170 BPM.",
            "confidence": 0.6,
        },
    }
    base.update(changes)
    return json.dumps(base)


def scripted(*replies):
    remaining = list(replies)
    calls = []

    def chat(messages, schema):
        calls.append(messages)
        return remaining.pop(0)

    chat.calls = calls
    return chat


IDS = {"e1", "e2", "e3", "e4", "e5"}


def test_valid_answer_parses():
    result = enrich.parse(answer(), VOCAB, IDS)

    assert result.style.value == "orchestral battle"


@pytest.mark.parametrize("change, message", [
    ({"style": {"evidence_ids": ["e4"], "value": "dubstep", "confidence": 0.5}},
     "not an allowed label"),
    ({"moods": {"evidence_ids": ["e9"], "value": ["tense"], "confidence": 0.5}},
     "no evidence with id e9"),
    ({"moods": {"evidence_ids": ["e3"], "value": ["tense", "unknown"], "confidence": 0.5}},
     "must stand alone"),
    ({"energy": {"evidence_ids": [], "value": "high", "confidence": 0.5}},
     "must cite evidence"),
    ({"energy": {"evidence_ids": ["e2"], "value": "high", "confidence": 1.5}},
     "less than or equal to 1"),
])  # fmt: skip
def test_invalid_answers_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        enrich.parse(answer(**change), VOCAB, IDS)


def test_unknown_needs_no_citation():
    unknown = {"evidence_ids": [], "value": ["unknown"], "confidence": 0.0}

    result = enrich.parse(answer(instrumentation=unknown), VOCAB, IDS)

    assert result.is_unknown("instrumentation")


def test_schema_matches_the_validator():
    schema = enrich.response_schema(VOCAB, sorted(IDS))
    style = schema["properties"]["style"]["properties"]["value"]["enum"]

    assert set(style) == set(VOCAB.styles) | {"unknown"}
    assert list(schema["properties"]["moods"]["properties"])[0] == "evidence_ids"
    assert "$ref" not in json.dumps(schema)


def test_supported_claims_pass_the_post_check():
    claims = enrich.check_claims(enrich.parse(answer(), VOCAB, IDS), RECORD, VOCAB)

    assert claims and all(c.supported for c in claims)
    assert {c.claim for c in claims if c.field == "description"} >= {"tense", "170"}


def test_claims_missing_from_cited_evidence_are_flagged():
    wrong = answer(
        instrumentation={"evidence_ids": ["e5"], "value": ["brass", "choir"], "confidence": 0.6},
        description={"evidence_ids": ["e3"], "value": "A tense theme by Koji Kondo at 120 BPM.",
                     "confidence": 0.5},
    )  # fmt: skip

    flagged = {(c.field, c.claim) for c in enrich.check_claims(
        enrich.parse(wrong, VOCAB, IDS), RECORD, VOCAB) if not c.supported}  # fmt: skip

    assert flagged == {
        ("instrumentation", "choir"),
        ("description", "Koji"),
        ("description", "Kondo"),
        ("description", "120"),
    }


def test_energy_needs_tempo_loudness_density_or_mood_evidence():
    title_only = answer(energy={"evidence_ids": ["e1"], "value": "high", "confidence": 0.5})

    claims = enrich.check_claims(enrich.parse(title_only, VOCAB, IDS), RECORD, VOCAB)

    assert [c.supported for c in claims if c.field == "energy"] == [False]


def test_invalid_output_is_retried_once_with_the_error():
    chat = scripted("not json", answer())

    outcome = enrich.enrich_one(chat, RECORD, VOCAB, "fake")

    assert outcome.valid and len(outcome.attempts) == 2
    assert "invalid" in chat.calls[1][-1]["content"]


def test_output_invalid_twice_is_logged_not_raised():
    outcome = enrich.enrich_one(scripted("{}", "{}"), RECORD, VOCAB, "fake")

    assert not outcome.valid
    assert all(a["error"] for a in outcome.attempts)


def test_baseline_prompt_shows_only_the_title():
    user = enrich.messages(Record(7, "Boss Theme", RECORD.items[:1]), VOCAB, baseline=True)[1]

    assert "[e1] title: Boss Theme" in user["content"]
    assert "tempo" not in user["content"]


def database(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    conn.execute("INSERT INTO tracks (track_id, file_path, file_hash, title)"
                 " VALUES (7, '7.mp3', 'h', 'Boss Theme')")  # fmt: skip
    conn.commit()
    return conn


def test_batch_caches_resumes_and_stores(tmp_path):
    conn = database(tmp_path)
    chat = scripted(answer())

    first = enrich.run_batch(conn, chat, [RECORD], VOCAB, "fake", tmp_path)
    second = enrich.run_batch(conn, scripted(), [RECORD], VOCAB, "fake", tmp_path)

    assert (first.done, second.done, second.cached) == (1, 0, 1)
    row = conn.execute("SELECT * FROM enrichment").fetchone()
    assert row["style"] == "orchestral battle"
    # Citations are stored as evidence table ids, not prompt ids.
    assert json.loads(row["evidence_ids"])["moods"] == [103]
    summary = enrich.summarize(enrich.load_outcomes(tmp_path, "fake", enrich.PROMPT_VERSION),
                               "fake", enrich.PROMPT_VERSION)  # fmt: skip
    assert (summary.valid_rate, summary.unsupported_rate) == (1.0, 0.0)


def test_changed_evidence_is_asked_again(tmp_path):
    conn = database(tmp_path)
    enrich.run_batch(conn, scripted(answer()), [RECORD], VOCAB, "fake", tmp_path)
    changed = Record(7, "Boss Theme", RECORD.items[:4] + [
        Item(106, "e5", "zero_shot_tag", "instrument:strings", 1.6)])  # fmt: skip
    strings = {"evidence_ids": ["e5"], "value": ["strings"], "confidence": 0.6}

    report = enrich.run_batch(conn, scripted(answer(instrumentation=strings)), [changed],
                              VOCAB, "fake", tmp_path)  # fmt: skip

    assert report.done == 1
    stored = conn.execute("SELECT instrumentation FROM enrichment").fetchone()[0]
    assert json.loads(stored) == ["strings"]


def test_invalid_cached_answers_are_kept_unless_retried(tmp_path):
    conn = database(tmp_path)
    enrich.run_batch(conn, scripted("{}", "{}"), [RECORD], VOCAB, "fake", tmp_path)

    kept = enrich.run_batch(conn, scripted(), [RECORD], VOCAB, "fake", tmp_path)
    retried = enrich.run_batch(conn, scripted(answer()), [RECORD], VOCAB, "fake", tmp_path,
                               retry_invalid=True)  # fmt: skip

    assert (kept.cached, retried.done) == (1, 1)
    assert conn.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0] == 1


def test_batch_order_is_fixed_and_mixed():
    order = enrich.batch_order(list(range(1, 101)))

    assert order == enrich.batch_order(list(range(100, 0, -1)))
    assert order[:10] != list(range(1, 11))
