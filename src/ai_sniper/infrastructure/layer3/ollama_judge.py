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
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

from ai_sniper.domain.layer1 import DetectionMethod

SCORE_MIN = 1.0
SCORE_MAX = 5.0
MAX_RESPONSE_TOKENS = 1024

_SYSTEM_PROMPT = (
    "You are an expert forensic linguist specializing in detecting modern 2025-2026 frontier LLMs "
    "(Claude, Gemini, ChatGPT, DeepSeek) on Reddit—including casual or 'stealth-prompted' AI posts "
    "that intentionally avoid obvious cliches, em-dashes, and bullet lists.\n"
    "Score authorship from 1.0 (clearly organic human) to 5.0 (clearly AI):\n"
    "- Strong HUMAN signals (1.0-2.0): genuine phone/typing friction (dropped letters, missing apostrophes "
    "like 'ive'/'dont', lowercase 'i', awkward phrasing, run-on thoughts), messy or slightly irrelevant "
    "real-life tangents, uneven pacing, raw/repetitive emotional venting, or idiosyncratic phrasing.\n"
    "- Strong MODERN AI signals (3.5-5.0): suspiciously clean narrative arc (hook -> tidy escalation -> "
    "reflective insight/question), unnaturally smooth paragraph transitions and balanced sentence cadence "
    "even while using casual slang, curated 'relatable' details that fit the story too neatly, articulate "
    "and well-paced emotional reflection, or polished phrasing with near-zero genuine typing friction.\n"
    "- Use the full 1.0-5.0 range; do not default subtle/casual AI to 1.5-2.0 if its structure and cadence "
    "feel synthetically composed. Judge style only, never the truth of the content.\n"
    'Respond with ONLY compact JSON: {"score": <float from 1.0 to 5.0>, "specificity": <float from 1.0 to 5.0>, "reason": "<short string>"}.'
)

_USER_TEMPLATE = "Score the following text from 1.0 to 5.0.\n\nText:\n{text}"

_USER_RICH_TEMPLATE = (
    "Evaluate the Reddit post below on two 1.0-5.0 scales:\n"
    "1) score (authorship): 1.0 = clearly organic human writing; 3.0 = genuinely ambiguous/hybrid; "
    "5.0 = clearly AI-written (including stealth-prompted casual AI).\n"
    "2) specificity: 1.0 = generic filler; 5.0 = dense with raw, unpolished personal details.\n\n"
    "Text:\n{text}\n\n"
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

    def inspect_rich(self, text: str) -> tuple[float, float, str]:
        """One Ollama call returning (authorship score, specificity score, judge reason)."""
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
        reason = str(payload.get("reason") or "").strip()[:500]
        return score, specificity, reason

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
        parsed_score = _coerce_numeric(raw_score)
        if parsed_score is None:
            raise LlmJudgeResponseError(f"llm judge reply missing numeric 'score': {content[:120]!r}")
        payload["score"] = parsed_score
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


def _consensus_average(values: list[float]) -> float:
    """Drop the two values furthest from the median and average the tightest cluster.

    With 5 votes, drops the 2 furthest outliers from the median and averages the
    remaining 3 (handles both symmetric and same-side double outliers). Falls back
    to the median when fewer than 4 votes succeed.
    """
    med = float(statistics.median(values))
    if len(values) <= 3:
        return med
    keep = len(values) - 2
    closest = sorted(values, key=lambda v: (abs(v - med), v))[:keep]
    return float(statistics.fmean(closest))


class VotingJudgeInspector(DetectionMethod):
    """Runs multiple judge delegates in parallel and averages the tightest cluster.

    With 5 votes, drops the 2 furthest outliers from the median and averages the
    remaining 3 to dampen cloud-side GPU/MoE batching jitter without adding
    wall-clock latency. Tolerates isolated malformed-JSON replies as long as at
    least one vote succeeds.
    """

    def __init__(self, judges: Sequence[LlmJudgeInspector]) -> None:
        if not judges:
            raise ValueError("VotingJudgeInspector requires at least one judge delegate")
        self._judges = tuple(judges)

    def inspect(self, text: str) -> float:
        return self.inspect_rich(text)[0]

    def inspect_rich(self, text: str) -> tuple[float, float, str]:
        if len(self._judges) == 1:
            return self._judges[0].inspect_rich(text)
        scores: list[float] = []
        specificities: list[float] = []
        reasons: list[str] = []
        last_error: Exception | None = None
        with ThreadPoolExecutor(max_workers=len(self._judges)) as pool:
            futures = [pool.submit(judge.inspect_rich, text) for judge in self._judges]
            for future in futures:
                try:
                    score, specificity, reason = future.result()
                    scores.append(score)
                    specificities.append(specificity)
                    if reason:
                        reasons.append(reason)
                except Exception as error:  # noqa: BLE001 - tolerate isolated vote failures
                    last_error = error
        if not scores:
            raise LlmJudgeUnavailableError(f"all {len(self._judges)} judge votes failed: {last_error}") from last_error
        joined = " | ".join(dict.fromkeys(reasons))  # dedupe, keep order
        return _consensus_average(scores), _consensus_average(specificities), joined


_MAX_SPECIFICITY = 5.0


@dataclass(frozen=True)
class JudgeVerdict:
    score: float
    specificity: float
    reason: str


def _coerce_numeric(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _specificity_defaults(raw: Any) -> float:
    parsed = _coerce_numeric(raw)
    if parsed is None:
        return 3.0  # neutral when the model omits the field
    return min(max(parsed, 1.0), _MAX_SPECIFICITY)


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
