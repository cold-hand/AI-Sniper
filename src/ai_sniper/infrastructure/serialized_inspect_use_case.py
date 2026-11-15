"""Concurrency guard for scoring requests.

The two models share Ollama's serving slot; concurrent scoring requests make
the slot evict-and-reload a model on nearly every call, which on a
VRAM-constrained host reduces scoring to minutes per call. All scoring is
serialized behind one re-entrant-free lock instead.
"""

from __future__ import annotations

import threading

from ai_sniper.application import InspectResult


class SerializedInspectUseCase:
    """Wraps InspectTextUseCase so at most one scoring runs at a time."""

    def __init__(self, use_case, *, lock: threading.Lock | None = None) -> None:
        self._use_case = use_case
        self._lock = lock or threading.Lock()

    def execute(self, text: str, method: str | None = None) -> InspectResult:
        with self._lock:
            if method is None:
                return self._use_case.execute(text)
            return self._use_case.execute(text, method)
