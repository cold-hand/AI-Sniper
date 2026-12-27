"""Local Ollama qualitative rubric inspector (layer 3).

Queries the local Ollama server (/api/chat, format=json, temperature 0) as a
strict forensic literary critic that scores RAW text from 1.0 (clearly organic
human writing with natural imperfections) to 5.0 (heavily synthetic LLM prose:
stock character names, melodramatic cliches, formulaic antithesis).

Failures raise typed infrastructure errors so the ensemble use case can omit
this layer gracefully instead of failing the whole request. Receives the RAW
text - never the ASCII-normalized copy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ai_sniper.domain.layer1 import DetectionMethod

SCORE_MIN = 1.0
SCORE_MAX = 5.0
MAX_RESPONSE_TOKENS = 1024

_SYSTEM_PROMPT = (
    "You are a strict forensic literary critic scoring prose for synthetic authorship. "
    "1.0 = clearly organic human writing with natural imperfections (digressions, irregular rhythm, loose grammar). "
    "5.0 = heavily synthetic LLM prose with stock character names, melodramatic cliches, formulaic antithesis "
    "structures (not X, but Y), over-uniform sentence rhythm, or generic imagery. "
    "Judge style only, never the truth of the content. "
    'Respond with ONLY compact JSON: {"score": <float from 1.0 to 5.0>, "reason": "<short string>"}.'
)

_USER_TEMPLATE = "Score the following text from 1.0 to 5.0.\n\nText:\n{text}"

_USER_RICH_TEMPLATE = (
    "Answer two questions about the text below, scoring each 1.0-5.0.\n"
    "Q1 authorship: 1.0 = clearly organic human writing with natural imperfections "
    "(digressions, irregular rhythm, loose grammar); 5.0 = heavily synthetic LLM prose.\n"
    "Q2 specificity: 1.0 = fully generic filler content; 5.0 = dense with concrete personal "
    "details or specific original ideas (names, dates, lived experiences, concrete claims).\n"
    "Judge style and content specificity only.\n"
    "Text:\n"
    "{text}\n\n"
    'Respond with ONLY compact JSON: {{"score": <float 1.0-5.0>, "specificity": <float 1.0-5.0>, '
    '"reason": "<short string>"}}.'
)


class LlmJudgeError(RuntimeError):
    """Base error for the layer-3 qualitative judge."""


class LlmJudgeUnavailableError(LlmJudgeError):
    """The Ollama server could not be reached or rejected the request."""


class LlmJudgeResponseError(LlmJudgeError):
    """The judge's reply was not the required JSON score contract."""


class LlmJudgeInspector(DetectionMethod):
    """Scores RAW text 1.0-5.0 through the local Ollama chat endpoint."""

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def inspect(self, text: str) -> float:
        return self.inspect_rich(text)[0]

    def inspect_rich(self, text: str) -> tuple[float, float]:
        """One Ollama call returning (authorship score, specificity score)."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_RICH_TEMPLATE.format(text=text)},
        ]
        try:
            body = self._client.chat_json(model=self._model, messages=messages, num_predict=MAX_RESPONSE_TOKENS)
        except Exception as error:  # transport/app errors from the Ollama client
            raise LlmJudgeUnavailableError(f"llm judge call failed: {error}") from error
        payload = self._parse_payload(body)
        score = min(max(float(payload["score"]), SCORE_MIN), SCORE_MAX)
        specificity = _specificity_defaults(payload.get("specificity"))
        return score, specificity

    def _parse_payload(self, body: Any) -> dict:
        content = ""
        if isinstance(body, dict):
            message = body.get("message")
            if isinstance(message, dict):
                content = str(message.get("content", ""))
        payload = _load_json_object(content)
        if payload is None:
            raise LlmJudgeResponseError("llm judge reply was not valid JSON")
        raw_score = payload.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise LlmJudgeResponseError(f"llm judge reply missing numeric 'score': {content[:120]!r}")
        return payload

    @staticmethod
    def _parse_score(body: Any) -> float:
        content = ""
        if isinstance(body, dict):
            message = body.get("message")
            if isinstance(message, dict):
                content = str(message.get("content", ""))
        payload = _load_json_object(content)
        if payload is None:
            raise LlmJudgeResponseError("llm judge reply was not valid JSON")
        raw_score = payload.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise LlmJudgeResponseError(f"llm judge reply missing numeric 'score': {content[:120]!r}")
        return min(max(float(raw_score), SCORE_MIN), SCORE_MAX)


_MAX_SPECIFICITY = 5.0


@dataclass(frozen=True)
class JudgeVerdict:
    score: float
    specificity: float
    reason: str


def _specificity_defaults(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 3.0  # neutral when the model omits the field
    return min(max(float(raw), 1.0), _MAX_SPECIFICITY)


def _load_json_object(content: str) -> dict | None:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`\n ")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
