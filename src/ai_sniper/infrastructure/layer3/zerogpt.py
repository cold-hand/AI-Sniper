"""ZeroGPT official-API inspector (layer 3, external detector).

POSTs {"text": ...} to api.zerogpt.com/api/detect/detectText with the
``ApiKey`` header and passes ``data.fakePercentage`` (0-100 "AI-generated
percentage") through unchanged as the score, 0 = human, 100 = AI.

Opt-in by design: the container registers this method only when
``ZERO_GPT_ENABLED`` is true AND a key is configured, because scoring
through it sends the submitted text to a third party. The RAW text is
sent as the user supplied it - external detectors must see exactly the
document the user sees.

Failures raise typed infrastructure errors so the ensemble use case can
omit this layer gracefully instead of failing the whole request.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from ai_sniper.domain.layer1 import DetectionMethod

DETECT_PATH = "/api/detect/detectText"
MAX_TEXT_CHARS = 6000  # public API rejects bodies beyond ~6k characters
SCORE_MAX = 100.0

_API_KEY_HEADER = "ApiKey"

class ZeroGptError(RuntimeError):
    """Base error for the external ZeroGPT detector layer."""


class ZeroGptUnavailableError(ZeroGptError):
    """The API could not be reached or rejected the request."""


class ZeroGptTextTooLongError(ZeroGptUnavailableError):
    """Text exceeds the API's ~6k-character body limit."""


class ZeroGptResponseError(ZeroGptError):
    """The API reply did not carry the documented numeric 'fakePercentage'."""


def _snippet(response: httpx.Response) -> str:
    return response.text[:160]


class ZeroGptClient:
    """Thin, dependency-injectable wrapper around ZeroGPT's detect endpoint."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        api_key: str = "",
        base_url: str = "https://api.zerogpt.com",
        timeout_s: float = 30.0,
        attempts: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("ZeroGptClient needs a non-empty api_key")
        self._client = http_client or httpx.Client(base_url=base_url, timeout=timeout_s)
        self._api_key = api_key
        self._attempts = max(1, attempts)

    def detect(self, text: str) -> dict[str, Any]:
        """One detection call; returns the parsed response body."""
        # The upstream field is `input_text` (validated 2026-12-05 against the
        # live API): a JSON body with any other field name returns HTTP 200
        # with data.textWords==0 and a silent fakePercentage=0.0 - which must
        # never masquerade as a score, hence the misparse guard in inspect().
        payload = {"input_text": text}
        failure: Exception | None = None
        for _ in range(self._attempts):
            try:
                response = self._client.post(
                    DETECT_PATH,
                    json=payload,
                    headers={_API_KEY_HEADER: self._api_key},
                )
            except httpx.TransportError as exc:
                failure = ZeroGptUnavailableError(f"ZeroGPT transport failure: {exc}")
                continue
            if response.is_success:
                return self._parse_body(response)
            if 400 <= response.status_code < 500:
                # auth/shape problems are not transient - do not retry
                raise ZeroGptUnavailableError(
                    f"ZeroGPT returned {response.status_code}: {_snippet(response)}"
                )
            failure = ZeroGptUnavailableError(
                f"ZeroGPT returned {response.status_code}: {_snippet(response)}"
            )
        raise failure if failure is not None else ZeroGptUnavailableError(
            "ZeroGPT request failed without an error"
        )

    def _parse_body(self, response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:  # json.JSONDecodeError subclasses ValueError
            raise ZeroGptResponseError(f"ZeroGPT returned malformed JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise ZeroGptResponseError("ZeroGPT response was not a JSON object")
        return body


class ZeroGptInspector(DetectionMethod):
    """Scores RAW text 0-100 through the official ZeroGPT API.

    The score is ``data.fakePercentage`` passed through unchanged so the
    calibration corpus sees ZeroGPT's own scale. Texts beyond the ~6k
    character body limit raise :class:`ZeroGptTextTooLongError` without
    any network call, so the ensemble omits them (never truncates
    silently - a truncated score would look like a real verdict).
    """

    def __init__(self, client: Any) -> None:
        self._client = client

    def inspect(self, text: str) -> float:
        if len(text) > MAX_TEXT_CHARS:
            raise ZeroGptTextTooLongError(
                f"ZeroGPT rejects bodies beyond ~{MAX_TEXT_CHARS} chars (got {len(text)})"
            )
        try:
            body = self._client.detect(text)
        except ZeroGptError:
            raise
        except Exception as error:  # noqa: BLE001 - transport errors from the injected client
            raise ZeroGptUnavailableError(f"ZeroGPT call failed: {error}") from error
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            raise ZeroGptResponseError("ZeroGPT response missing the 'data' object")
        raw = data.get("fakePercentage")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ZeroGptResponseError(
                f"ZeroGPT response missing numeric 'fakePercentage': {str(body)[:120]!r}"
            )
        if float(raw) == 0.0 and data.get("textWords") == 0 and not data.get("input_text"):
            # The API accepted the request but ingested nothing (schema drift
            # or transport mangling). A genuine 0% verdict reports word counts.
            raise ZeroGptResponseError(
                "ZeroGPT parsed the request as EMPTY text (textWords=0) - "
                "request/body schema mismatch; refusing to read this as 0% human"
            )
        return min(max(float(raw), 0.0), SCORE_MAX)


_json = json  # re-export guard: json belongs to parse paths, not call paths
