"""HTTP client adapter for the AI-Sniper scoring API (local FastAPI or GCP API Gateway)."""

from __future__ import annotations

import math
from typing import Any, Protocol

import httpx

from bot.domain.models import InspectionScore


class HttpResponseLike(Protocol):
    status_code: int
    text: str

    def json(self) -> Any: ...


class HttpClientLike(Protocol):
    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
        timeout: float,
    ) -> HttpResponseLike: ...


class HttpAiSniperClient:
    def __init__(
        self,
        endpoint_url: str,
        api_key: str = "",
        timeout_s: float = 90.0,
        http_client: HttpClientLike | None = None,
    ) -> None:
        if not endpoint_url.strip():
            raise ValueError("HttpAiSniperClient requires a non-empty endpoint_url")
        self._endpoint_url = endpoint_url.strip()
        self._api_key = api_key.strip()
        self._timeout_s = timeout_s
        self._http = http_client or httpx.Client()

    def inspect(self, text: str) -> InspectionScore | None:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-api-key"] = self._api_key

        response = self._http.post(
            self._endpoint_url,
            headers=headers,
            json={"text": text},
            timeout=self._timeout_s,
        )

        if response.status_code == 422:
            return None
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(
                f"AI-Sniper request failed with HTTP {response.status_code}: {response.text[:200]}"
            )

        payload = response.json()
        raw_likelihood = payload.get("ai_likelihood") if isinstance(payload, dict) else None
        if not isinstance(raw_likelihood, (int, float)) or not math.isfinite(raw_likelihood):
            raise RuntimeError("AI-Sniper response missing numeric ai_likelihood")

        raw_share = payload.get("estimated_ai_share")
        estimated_share = (
            float(raw_share)
            if isinstance(raw_share, (int, float)) and math.isfinite(raw_share)
            else None
        )
        verdict = payload.get("verdict")
        verdict_str = verdict.strip() if isinstance(verdict, str) and verdict.strip() else "unknown"

        return InspectionScore(
            ai_likelihood=float(raw_likelihood),
            estimated_ai_share=estimated_share,
            verdict=verdict_str,
        )
