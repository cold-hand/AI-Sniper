"""Isolate the app -> Ollama HTTP path: run the adapter directly, no FastAPI."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TEXT = "The mitochondria is the powerhouse of the cell, producing ATP for energy."

for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "NO_PROXY", "no_proxy"):
    print(f"env {key}={os.environ.get(key)!r}")

from ai_sniper.infrastructure import Container, Settings  # noqa: E402

container = Container(Settings.from_env())
started = time.perf_counter()
container.build()
print(f"built in {time.perf_counter() - started:.1f}s")

for role in ("performer", "observer"):
    model = getattr(container, role)
    started = time.perf_counter()
    stats = model.next_token_stats(TEXT)
    print(f"{role}: {len(stats)} positions in {time.perf_counter() - started:.1f}s "
          f"(first ranked={stats[0].ranked[:2] if stats else None})")
