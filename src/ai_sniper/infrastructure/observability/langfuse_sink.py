"""Langfuse trace adapter (self-hosted stack, docker.langfuse.com/langfuse:4).

Contract: trace_inspection NEVER raises - observability must not be able to
break scoring. The v3 SDK batches over OpenTelemetry in a background exporter,
so calls are non-blocking; keys come from LANGFUSE_PUBLIC_KEY /
LANGFUSE_SECRET_KEY / LANGFUSE_HOST (SDK reads them from the environment).
"""

from __future__ import annotations

from typing import Any

from ai_sniper.application.observability import ObservationSink


class LangfuseObservationSink(ObservationSink):
    """Result-level tracer: one trace per served inspection."""

    def __init__(
        self,
        *,
        weights_sha: str,
        window_words: int | None,
        window_stride_words: int | None,
        share_review_threshold: int,
        max_text_chars: int = 8000,
    ) -> None:
        from langfuse import get_client  # lazy: only when the sink is actually built

        self._client = get_client()
        self._weights_sha = weights_sha
        self._window_words = window_words
        self._window_stride_words = window_stride_words
        self._share_review_threshold = share_review_threshold
        self._max_text_chars = max_text_chars

    def trace_inspection(
        self,
        name: str,
        *,
        text: str,
        output: dict[str, Any],
        latency_ms: float,
        metadata: dict[str, Any],
    ) -> None:
        try:
            span = self._client.start_observation(
                name=name,
                input={"text": text[: self._max_text_chars]},
                metadata={
                    "stack": "ai-sniper",
                    "weights_sha256": self._weights_sha,
                    "window_words": self._window_words,
                    "window_stride_words": self._window_stride_words,
                    "share_review_threshold": self._share_review_threshold,
                    **metadata,
                },
            )
            span.update(output=output, metadata={"latency_ms": round(latency_ms, 1)})
            span.end()
        except Exception:  # noqa: BLE001 - never break scoring on trace failure
            pass

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception:  # noqa: BLE001
            pass
