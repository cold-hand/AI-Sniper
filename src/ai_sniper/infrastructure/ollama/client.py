"""HTTP client for Ollama's generation API.

Only what the Binoculars scoring loop needs: generation with raw prompts
(no chat templating) and one generated token carrying logprobs. Scoring
options are pinned so both observer and performer report their
distributions on the same footing.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from .errors import OllamaError

# Neutralised sampling pipeline: temperature 1 with no filtering keeps the
# reported logprobs as close to the raw model distribution as Ollama allows.
SCORING_OPTIONS: dict[str, float] = {
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0,
    "repeat_penalty": 1.0,
}

GENERATE_PATH = "/api/generate"
CHAT_PATH = "/api/chat"


class OllamaClient:
    """Thin, dependency-injectable wrapper around Ollama's /api/generate."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        base_url: str = "http://127.0.0.1:11434",
        keep_alive: str = "30m",
        timeout_s: float = 300.0,
        attempts: int = 3,
    ) -> None:
        self._client = http_client or httpx.Client(base_url=base_url, timeout=timeout_s)
        self._keep_alive = keep_alive
        self._attempts = attempts

    def generate_raw(self, model: str, prompt: str, *, top_logprobs: int, num_predict: int = 1) -> dict[str, Any]:
        """Generate ``num_predict`` tokens for a raw prompt, with logprobs."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "raw": True,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "keep_alive": self._keep_alive,
            # num_predict MUST live inside options on current Ollama builds;
            # an unbounded generation captures the llama-server slot and
            # starves every other request until the runner is evicted.
            "options": {
                **SCORING_OPTIONS,
                "num_predict": num_predict,
            },
        }
        failure: Exception | None = None
        for _ in range(self._attempts):
            try:
                response = self._client.post(GENERATE_PATH, json=payload)
            except httpx.TransportError as exc:
                failure = OllamaError(f"Ollama transport failure: {exc}")
                continue
            if response.is_success:
                return self._parse_body(response)
            if 400 <= response.status_code < 500:
                raise OllamaError(f"Ollama returned {response.status_code}: {_snippet(response)}")
            failure = OllamaError(f"Ollama returned {response.status_code}: {_snippet(response)}")
        raise failure if failure is not None else OllamaError("Ollama request failed without an error")

    def _parse_body(self, response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned malformed JSON: {exc}") from exc
        if isinstance(body, dict) and body.get("error"):
            raise OllamaError(f"Ollama rejected the scoring request: {body['error']}")
        return body

    def chat_json(self, model: str, messages: list[dict[str, str]], *, num_predict: int = 1024) -> dict[str, Any]:
        """Chat completion with forced JSON output (layer-3 judge).

        temperature 0 + format json + think=False: deterministic structured rubric scores
        even on reasoning/thinking cloud models (e.g. glm-5.3-flash:cloud).
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "num_predict": num_predict,
            },
        }
        failure: Exception | None = None
        for _ in range(self._attempts):
            try:
                response = self._client.post(CHAT_PATH, json=payload)
            except httpx.TransportError as exc:
                failure = OllamaError(f"Ollama transport failure: {exc}")
                continue
            if response.is_success:
                return self._parse_body(response)
            if 400 <= response.status_code < 500:
                raise OllamaError(f"Ollama returned {response.status_code}: {_snippet(response)}")
            failure = OllamaError(f"Ollama returned {response.status_code}: {_snippet(response)}")
        raise failure if failure is not None else OllamaError("Ollama request failed without an error")


def _snippet(response: httpx.Response) -> str:
    return response.text[:200]
