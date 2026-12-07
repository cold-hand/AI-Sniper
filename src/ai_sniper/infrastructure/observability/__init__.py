"""Infrastructure observability adapters (Langfuse self-hosted)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from ai_sniper.application.observability import NoopObservationSink, ObservationSink

MAX_TEXT_CHARS = 8000  # trace the head of long posts; drift metrics need features, not full text


def weights_sha256_of(path: str | Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "unknown"


def build_observability_sink(settings, *, weights_path: str | None = None) -> ObservationSink:
    """Disabled unless BOTH langfuse keys are configured; degrades to Noop."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        return NoopObservationSink()
    try:
        from .langfuse_sink import LangfuseObservationSink

        return LangfuseObservationSink(
            weights_sha=weights_sha256_of(weights_path or settings.document_weights_path),
            window_words=settings.window_words,
            window_stride_words=settings.window_stride_words,
            share_review_threshold=settings.share_review_threshold,
        )
    except Exception as error:  # noqa: BLE001 - observability degrades, never breaks scoring
        print(f"note: langfuse observability disabled ({error}); traces are no-ops", flush=True)
        return NoopObservationSink()


__all__ = ["build_observability_sink", "weights_sha256_of", "NoopObservationSink", "ObservationSink"]
