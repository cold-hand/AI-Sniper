"""Observability port: result-level tracing that must never break scoring.

The sink receives the FINAL artifact of an inspection (input text, output
scores, latency, metadata) - not intermediate layer internals. Implementations
are allowed to no-op (disabled), batch asynchronously, or swallow their own
errors: scoring semantics never depend on observability.
"""

from __future__ import annotations

from typing import Any, Protocol


class ObservationSink(Protocol):
    def trace_inspection(
        self,
        name: str,
        *,
        text: str,
        output: dict[str, Any],
        latency_ms: float,
        metadata: dict[str, Any],
    ) -> None: ...  # pragma: no cover - protocol


class NoopObservationSink:
    """Disabled default: zero cost, zero behavior."""

    def trace_inspection(
        self,
        name: str,
        *,
        text: str,
        output: dict[str, Any],
        latency_ms: float,
        metadata: dict[str, Any],
    ) -> None:
        return None
