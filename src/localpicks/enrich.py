"""LLM enrichment over a track's evidence record, with citations and an
`unknown` path.

The model fills five fields: moods, energy, style, instrumentation and a
short description. Each field carries the evidence ids it relies on and a
confidence. Moods, style and instruments must come from the zero-shot
vocabulary, so the output can be scored against hand labels; the JSON schema
handed to Ollama enforces that, and Pydantic checks it again.

Guardrails:
- The prompt allows only what the evidence states; unsupported fields come
  back as "unknown" with no citations.
- Invalid output is retried once with the validation error, then logged.
- A post-check flags every claim its cited evidence does not contain.

The baseline asks the same model about the title alone and lets it use what
it knows; comparing the two shows what the audio evidence adds.

Each answer is cached as one JSON file per track, keyed by model, prompt
version and a fingerprint of the evidence, so a batch can stop and resume.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, model_validator

from localpicks.evidence import AUDIO_FEATURE, NEIGHBOUR, Record, snapshot
from localpicks.llm import MAX_ATTEMPTS, ChatFn
from localpicks.zero_shot import CATEGORIES, EVIDENCE_TYPE, display, load_prompts

TAG_TYPES = (EVIDENCE_TYPE, NEIGHBOUR)

PROMPT_VERSION = "evidence-v1"
BASELINE_VERSION = "title-only-v1"
UNKNOWN = "unknown"
ENERGY = ("low", "medium", "high")
LIST_LIMITS = {"moods": 3, "instrumentation": 4}
FIELDS = ("moods", "energy", "style", "instrumentation", "description")
ORDER_SEED = 565

# Ollama settings for the batch: deterministic output, room for the evidence,
# and the model kept loaded between tracks.
OLLAMA_OPTIONS = {"temperature": 0, "seed": ORDER_SEED, "num_ctx": 4096}
KEEP_ALIVE = "30m"

# Audio features that bear on energy; any cited mood tag also counts.
ENERGY_FEATURES = ("tempo", "loudness", "note density")


# --------------------------------------------------------------------------
# Vocabulary and schema


@dataclass(frozen=True)
class Vocabulary:
    moods: tuple[str, ...]
    styles: tuple[str, ...]
    instruments: tuple[str, ...]

    @property
    def all_terms(self) -> tuple[str, ...]:
        return self.moods + self.styles + self.instruments

    def allowed(self, name: str) -> tuple[str, ...]:
        return {"moods": self.moods, "style": self.styles,
                "instrumentation": self.instruments, "energy": ENERGY}[name]  # fmt: skip


def vocabulary(text: str | None = None) -> Vocabulary:
    prompts = load_prompts(text)
    words = {c: tuple(display(l) for c2, l in zip(prompts.categories, prompts.labels) if c2 == c)
             for c in CATEGORIES}  # fmt: skip
    return Vocabulary(words["mood"], words["style"], words["instrument"])


def response_schema(vocab: Vocabulary, ids: list[str]) -> dict:
    """A flat JSON schema (no $refs) that Ollama turns into a grammar.

    evidence_ids comes first in each field so the model picks its evidence
    before it makes the claim.
    """
    cite = {"type": "array", "items": {"type": "string", "enum": list(ids)}, "uniqueItems": True}
    confidence = {"type": "number", "minimum": 0, "maximum": 1}

    def entry(value: dict) -> dict:
        return {
            "type": "object",
            "properties": {"evidence_ids": cite, "value": value, "confidence": confidence},
            "required": ["evidence_ids", "value", "confidence"],
            "additionalProperties": False,
        }

    def labels(name: str) -> dict:
        return {"type": "array", "minItems": 1, "maxItems": LIST_LIMITS[name],
                "items": {"type": "string", "enum": [*vocab.allowed(name), UNKNOWN]}}  # fmt: skip

    properties = {
        "moods": entry(labels("moods")),
        "energy": entry({"type": "string", "enum": [*ENERGY, UNKNOWN]}),
        "style": entry({"type": "string", "enum": [*vocab.styles, UNKNOWN]}),
        "instrumentation": entry(labels("instrumentation")),
        "description": entry({"type": "string"}),
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(FIELDS),
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Validation


class Cited(BaseModel):
    evidence_ids: list[str]
    confidence: float = Field(ge=0, le=1)


class LabelList(Cited):
    value: list[str] = Field(min_length=1)


class Label(Cited):
    value: str


class Enrichment(BaseModel):
    """Validated with context={"vocab": Vocabulary, "ids": set of local ids}."""

    moods: LabelList
    energy: Label
    style: Label
    instrumentation: LabelList
    description: Label

    @model_validator(mode="after")
    def check(self, info: ValidationInfo) -> Enrichment:
        context = info.context or {}
        vocab: Vocabulary | None = context.get("vocab")
        ids: set[str] = context.get("ids", set())
        problems = []
        for name in FIELDS:
            item = getattr(self, name)
            unknown_ids = [i for i in item.evidence_ids if i not in ids]
            if unknown_ids:
                problems.append(f"{name}: no evidence with id {', '.join(unknown_ids)}")
            values = item.value if isinstance(item.value, list) else [item.value]
            values = [v.strip() for v in values]
            if UNKNOWN in values and len(values) > 1:
                problems.append(f"{name}: 'unknown' must stand alone")
            if name in LIST_LIMITS and len(values) > LIST_LIMITS[name]:
                problems.append(f"{name}: at most {LIST_LIMITS[name]} labels")
            if name in LIST_LIMITS and len(set(values)) != len(values):
                problems.append(f"{name}: repeated label")
            if vocab is not None and name != "description":
                outside = [v for v in values if v not in (*vocab.allowed(name), UNKNOWN)]
                if outside:
                    problems.append(f"{name}: not an allowed label: {', '.join(outside)}")
            if name == "description" and not values[0]:
                problems.append("description: empty; use 'unknown'")
            if values != [UNKNOWN] and not item.evidence_ids:
                problems.append(f"{name}: a known value must cite evidence")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def is_unknown(self, name: str) -> bool:
        value = getattr(self, name).value
        return value == [UNKNOWN] or value == UNKNOWN


def parse(raw: str, vocab: Vocabulary, ids: set[str]) -> Enrichment:
    return Enrichment.model_validate_json(raw, context={"vocab": vocab, "ids": ids})


# --------------------------------------------------------------------------
# Prompts

_EVIDENCE_SYSTEM = """\
You label tracks in a video game music library for a recommender.
You get numbered evidence about one track: its file tags, audio features \
measured from the recording, audio tags from the CLAP model, the cluster of \
similar-sounding tracks it belongs to, and tags shared by its nearest \
neighbours.

Rules:
- Use only the evidence. Do not use anything you may know about the game, \
the composer or the piece; a famous title is not evidence of how this \
recording sounds.
- Every field lists the ids of the evidence it relies on in evidence_ids.
- If the evidence does not support a field, its value is "unknown" (for \
lists, ["unknown"]) and evidence_ids is empty.
- Moods, style and instrumentation must be labels from the allowed lists. \
Prefer labels the CLAP tags or neighbour tags name.
- Energy is low, medium or high, judged from tempo, loudness, note density \
and mood evidence.
- The description is one or two plain sentences about how the track sounds. \
It may only state what its cited evidence says; no names, numbers or \
details that are not in that evidence.
- Confidence runs from 0 to 1: how strongly the cited evidence supports \
the value."""

_BASELINE_SYSTEM = """\
You label tracks in a video game music library for a recommender.
You get only the track's title. Use what you know about the piece to \
describe how it sounds.

Rules:
- Every field that relies on the title cites it: evidence_ids ["e1"].
- If you cannot tell, the value is "unknown" (for lists, ["unknown"]) and \
evidence_ids is empty.
- Moods, style and instrumentation must be labels from the allowed lists.
- Energy is low, medium or high.
- The description is one or two plain sentences about how the track sounds.
- Confidence runs from 0 to 1: how sure you are of the value."""


def messages(record: Record, vocab: Vocabulary, baseline: bool = False) -> list[dict]:
    heading = "Title" if baseline else "Evidence"
    user = "\n".join([
        f"{heading}:",
        *record.lines(),
        "",
        f"Allowed moods (up to {LIST_LIMITS['moods']}): {', '.join(vocab.moods)}",
        f"Allowed styles (one): {', '.join(vocab.styles)}",
        f"Allowed instruments (up to {LIST_LIMITS['instrumentation']}): "
        f"{', '.join(vocab.instruments)}",
        "Reply with JSON only.",
    ])  # fmt: skip
    return [
        {"role": "system", "content": _BASELINE_SYSTEM if baseline else _EVIDENCE_SYSTEM},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------
# Post-check: is every claim in its cited evidence?

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_NOT_NAMES = {"the", "this", "it", "its", "a", "an", "clap", "mert", "bpm", "db", "hz"}


@dataclass(frozen=True)
class Claim:
    field: str
    claim: str
    supported: bool


def check_claims(result: Enrichment, record: Record, vocab: Vocabulary) -> list[Claim]:
    items = record.by_local_id()
    claims = []
    for name in FIELDS:
        if result.is_unknown(name):
            continue
        entry = getattr(result, name)
        cited = [items[i] for i in entry.evidence_ids if i in items]
        text = " ".join(i.text for i in cited)
        if name == "energy":
            supported = any(
                (i.type == AUDIO_FEATURE and i.value.split(":", 1)[0] in ENERGY_FEATURES)
                or (i.type in TAG_TYPES and _mentions(i.text, vocab.moods))
                for i in cited
            )
            claims.append(Claim(name, entry.value, supported))
        elif name == "description":
            claims += [Claim(name, c, ok) for c, ok in _description_claims(entry.value, text, vocab)]
        else:
            for value in entry.value if isinstance(entry.value, list) else [entry.value]:
                claims.append(Claim(name, value, _contains(text, value)))
    return claims


def _description_claims(description: str, cited: str, vocab: Vocabulary):
    """Vocabulary terms, numbers and names in the description, each checked
    against the text of the evidence it cites."""
    lowered = description.lower()
    for term in vocab.all_terms:
        if _contains(lowered, term):
            yield term, _contains(cited, term)
    cited_numbers = [float(n) for n in _NUMBER.findall(cited)]
    for number in _NUMBER.findall(description):
        value = float(number)
        yield number, any(abs(value - n) <= max(0.5, 0.02 * abs(n)) for n in cited_numbers)
    for sentence in re.split(r"(?<=[.!?])\s+", description):
        words = _WORD.findall(sentence)
        for word in words[1:]:  # the first word of a sentence is capitalised anyway
            if word[0].isupper() and word.lower() not in _NOT_NAMES:
                yield word, word.lower() in cited.lower()


def _contains(text: str, term: str) -> bool:
    pattern = r"(?<![a-z])" + re.escape(term.lower()).replace(r"\ ", r"[\s\-_]+") + r"(?![a-z])"
    return re.search(pattern, text.lower()) is not None


def _mentions(text: str, terms: tuple[str, ...]) -> bool:
    return any(_contains(text, t) for t in terms)


# --------------------------------------------------------------------------
# One track


@dataclass
class Outcome:
    track_id: int
    model: str
    prompt_version: str
    fingerprint: str
    evidence: list[dict]
    attempts: list[dict] = field(default_factory=list)
    result: dict | None = None
    claims: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def valid(self) -> bool:
        return self.result is not None


def enrich_one(
    chat: ChatFn, record: Record, vocab: Vocabulary, model: str, baseline: bool = False
) -> Outcome:
    """Ask once; on invalid output, ask again with the error. Never raises
    for bad output: the outcome records every attempt."""
    ids = [item.local_id for item in record.items]
    schema = response_schema(vocab, ids)
    history = messages(record, vocab, baseline)
    outcome = Outcome(
        record.track_id, model, BASELINE_VERSION if baseline else PROMPT_VERSION,
        record.fingerprint(), snapshot(record),
    )  # fmt: skip
    started = time.perf_counter()
    for _ in range(MAX_ATTEMPTS):
        raw = chat(history, schema)
        try:
            result = parse(raw, vocab, set(ids))
        except ValidationError as exc:
            error = _short_error(exc)
            outcome.attempts.append({"raw": raw, "error": error})
            history = history + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That reply was invalid: {error}. "
                                            "Send the corrected JSON only."},
            ]  # fmt: skip
            continue
        outcome.attempts.append({"raw": raw, "error": None})
        outcome.result = result.model_dump()
        outcome.claims = [c.__dict__ for c in check_claims(result, record, vocab)]
        break
    outcome.seconds = time.perf_counter() - started
    return outcome


def _short_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors()[:5]:
        where = ".".join(str(p) for p in error["loc"]) or "reply"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


# --------------------------------------------------------------------------
# Cache and batch


def cache_file(data_dir: Path, model: str, prompt_version: str, track_id: int) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return data_dir / "enrichment" / slug / prompt_version / f"{track_id}.json"


def load_outcome(path: Path) -> Outcome | None:
    if not path.exists():
        return None
    return Outcome(**json.loads(path.read_text("utf-8")))


def save_outcome(path: Path, outcome: Outcome) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(outcome.__dict__, ensure_ascii=False, indent=1), "utf-8")
    partial.replace(path)


def batch_order(track_ids: list[int]) -> list[int]:
    """A fixed shuffle, so a run stopped part way covers the whole library."""
    ordered = sorted(track_ids)
    random.Random(ORDER_SEED).shuffle(ordered)
    return ordered


@dataclass
class BatchReport:
    done: int = 0
    cached: int = 0
    invalid: int = 0


def run_batch(
    conn: sqlite3.Connection,
    chat: ChatFn,
    records: list[Record],
    vocab: Vocabulary,
    model: str,
    data_dir: Path,
    baseline: bool = False,
    retry_invalid: bool = False,
    progress: Callable[[int, int, Outcome | None], None] | None = None,
) -> BatchReport:
    version = BASELINE_VERSION if baseline else PROMPT_VERSION
    report = BatchReport()
    for count, record in enumerate(records, start=1):
        path = cache_file(data_dir, model, version, record.track_id)
        cached = load_outcome(path)
        if cached and cached.fingerprint == record.fingerprint() and (
            cached.valid or not retry_invalid
        ):
            report.cached += 1
            store(conn, cached, record)
            if progress:
                progress(count, len(records), None)
            continue
        outcome = enrich_one(chat, record, vocab, model, baseline)
        save_outcome(path, outcome)
        store(conn, outcome, record)
        report.done += 1
        report.invalid += not outcome.valid
        if progress:
            progress(count, len(records), outcome)
    return report


def store(conn: sqlite3.Connection, outcome: Outcome, record: Record) -> None:
    """Write a valid outcome to the enrichment table, citing evidence_id rows."""
    with conn:
        conn.execute(
            "DELETE FROM enrichment WHERE track_id = ? AND model = ? AND prompt_version = ?",
            (outcome.track_id, outcome.model, outcome.prompt_version),
        )
        if not outcome.valid:
            return
        result = outcome.result
        ids = {e["id"]: e["evidence_id"] for e in outcome.evidence}
        conn.execute(
            "INSERT INTO enrichment (track_id, model, prompt_version, moods, energy, style,"
            " instrumentation, description, evidence_ids, confidence, seconds_taken)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                outcome.track_id, outcome.model, outcome.prompt_version,
                json.dumps(result["moods"]["value"]), result["energy"]["value"],
                result["style"]["value"], json.dumps(result["instrumentation"]["value"]),
                result["description"]["value"],
                json.dumps({f: [ids[i] for i in result[f]["evidence_ids"] if i in ids]
                            for f in FIELDS}),
                json.dumps({f: result[f]["confidence"] for f in FIELDS}),
                outcome.seconds,
            ),
        )  # fmt: skip


# --------------------------------------------------------------------------
# Summary


@dataclass(frozen=True)
class Summary:
    model: str
    prompt_version: str
    tracks: int
    valid: int
    first_try: int
    unknown: dict[str, float]
    claims: int
    unsupported: int
    seconds_mean: float
    seconds_median: float

    @property
    def valid_rate(self) -> float:
        return self.valid / self.tracks if self.tracks else 0.0

    @property
    def unsupported_rate(self) -> float:
        return self.unsupported / self.claims if self.claims else 0.0


def load_outcomes(data_dir: Path, model: str, prompt_version: str) -> list[Outcome]:
    folder = cache_file(data_dir, model, prompt_version, 0).parent
    return [load_outcome(p) for p in sorted(folder.glob("*.json"))] if folder.exists() else []


def summarize(outcomes: list[Outcome], model: str, prompt_version: str) -> Summary:
    valid = [o for o in outcomes if o.valid]
    claims = [c for o in valid for c in o.claims]
    seconds = sorted(o.seconds for o in outcomes)
    unknown = {
        f: (sum(o.result[f]["value"] in (UNKNOWN, [UNKNOWN]) for o in valid) / len(valid))
        if valid else 0.0
        for f in FIELDS
    }  # fmt: skip
    return Summary(
        model, prompt_version, len(outcomes), len(valid),
        sum(o.valid and len(o.attempts) == 1 for o in outcomes), unknown,
        len(claims), sum(not c["supported"] for c in claims),
        sum(seconds) / len(seconds) if seconds else 0.0,
        seconds[len(seconds) // 2] if seconds else 0.0,
    )  # fmt: skip


def write_summary(rows: list[Summary], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "prompt_version", "tracks", "schema_valid_rate",
                         "valid_first_try", "claims", "unsupported_claim_rate",
                         *[f"unknown_{f}" for f in FIELDS], "seconds_mean", "seconds_median"])  # fmt: skip
        for r in rows:
            writer.writerow([r.model, r.prompt_version, r.tracks, f"{r.valid_rate:.4f}",
                             r.first_try, r.claims, f"{r.unsupported_rate:.4f}",
                             *[f"{r.unknown[f]:.4f}" for f in FIELDS],
                             f"{r.seconds_mean:.2f}", f"{r.seconds_median:.2f}"])  # fmt: skip


def write_details(
    conn: sqlite3.Connection, outcomes: list[Outcome], claims_path: Path, failures_path: Path
) -> None:
    titles = dict(conn.execute("SELECT track_id, title FROM tracks").fetchall())
    claims_path.parent.mkdir(parents=True, exist_ok=True)
    with claims_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "title", "prompt_version", "field", "claim", "supported"])
        for o in outcomes:
            for c in o.claims:
                writer.writerow([o.track_id, titles.get(o.track_id), o.prompt_version,
                                 c["field"], c["claim"], c["supported"]])  # fmt: skip
    with failures_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "title", "prompt_version", "attempt", "error", "raw"])
        for o in outcomes:
            if o.valid:
                continue
            for n, attempt in enumerate(o.attempts, start=1):
                writer.writerow([o.track_id, titles.get(o.track_id), o.prompt_version, n,
                                 attempt["error"], attempt["raw"][:2000]])  # fmt: skip
