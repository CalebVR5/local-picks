"""Local LLM access through Ollama, with schema-checked JSON output."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Literal

import ollama
from pydantic import BaseModel, Field, ValidationError

# Takes (messages, json_schema) and returns the raw model text.
ChatFn = Callable[[list[dict], dict], str]

MAX_ATTEMPTS = 2

_SMOKE_SYSTEM_PROMPT = (
    "You describe music using only the evidence provided. Never use outside "
    "knowledge. If the evidence does not support a field, use 'unknown' or an "
    "empty list. Cite the ids of the evidence you used."
)
_SMOKE_EVIDENCE = {
    "e1": "tempo: 174 BPM",
    "e2": "zero-shot tag: tense boss music (score 0.81)",
    "e3": "zero-shot tag: orchestral battle theme (score 0.77)",
}
_SMOKE_QUESTION = (
    "Evidence: {evidence}\n"
    "Fill in moods, energy and composer. No evidence names the composer."
)


class SmokeResult(BaseModel):
    moods: list[str]
    energy: Literal["low", "medium", "high", "unknown"]
    composer: str
    evidence_ids: list[Literal["e1", "e2", "e3"]]
    confidence: float = Field(ge=0, le=1)


class LLMOutputError(Exception):
    """The model did not return valid output within the allowed attempts."""


@dataclass(frozen=True)
class SmokeReport:
    result: SmokeResult
    seconds: float
    attempts: int


def ollama_chat(
    model: str, host: str, options: dict | None = None, keep_alive: str | None = None
) -> ChatFn:
    client = ollama.Client(host=host)

    def chat(messages: list[dict], schema: dict) -> str:
        response = client.chat(
            model=model,
            messages=messages,
            format=schema,
            options=options or {"temperature": 0},
            keep_alive=keep_alive,
        )
        return response.message.content or ""

    return chat


def installed_models(host: str) -> list[str]:
    """Models Ollama has pulled; asks the server, runs no inference."""
    return [m.model for m in ollama.Client(host=host).list().models]


def run_smoke_test(chat: ChatFn) -> SmokeReport:
    """Request schema-constrained JSON, retrying once if it is invalid."""
    messages = [
        {"role": "system", "content": _SMOKE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _SMOKE_QUESTION.format(evidence=json.dumps(_SMOKE_EVIDENCE)),
        },
    ]
    schema = SmokeResult.model_json_schema()
    started = time.perf_counter()
    error: ValidationError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = chat(messages, schema)
        try:
            result = SmokeResult.model_validate_json(raw)
        except ValidationError as exc:
            error = exc
            continue
        return SmokeReport(result, time.perf_counter() - started, attempt)

    raise LLMOutputError(f"Invalid output after {MAX_ATTEMPTS} attempts: {error}")
