"""Probe the ZeroGPT official API with one text file (online smoke tool).

Usage (key + enable flag via env, user-level or shell):
    ZERO_GPT_ENABLED=true ZERO_GPT_API_KEY=... python scripts/probe_zerogpt.py path/to/text.txt

Prints fakePercentage / isHuman and the round-trip time. Exits non-zero on
typed ZeroGptError failures with the error class name, never a traceback.
Skips (exit 3) when the layer is not enabled/keyed.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.infrastructure.config import Settings  # noqa: E402
from ai_sniper.infrastructure.layer3.zerogpt import (  # noqa: E402
    ZeroGptClient,
    ZeroGptError,
    ZeroGptInspector,
)


def main() -> int:
    settings = Settings.from_env()
    if not settings.enable_zerogpt or not settings.zerogpt_api_key:
        print("SKIP: set ZERO_GPT_ENABLED=true and ZERO_GPT_API_KEY to use this probe")
        return 3
    if len(sys.argv) != 2:
        print("usage: python scripts/probe_zerogpt.py <text-file>")
        return 2
    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"no such file: {path}")
        return 2
    text = path.read_text(encoding="utf-8")
    inspector = ZeroGptInspector(
        client=ZeroGptClient(
            api_key=settings.zerogpt_api_key,
            base_url=settings.zerogpt_url,
            timeout_s=settings.zerogpt_timeout_s,
        )
    )
    started = time.perf_counter()
    try:
        score = inspector.inspect(text)
    except ZeroGptError as error:
        print(f"FAIL {type(error).__name__}: {error}")
        return 1
    elapsed = time.perf_counter() - started
    print(f"chars={len(text)} fakePercentage={score:.1f} time={elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
