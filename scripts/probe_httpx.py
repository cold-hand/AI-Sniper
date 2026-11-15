"""Stage-by-stage isolation: httpx alone, then the adapter, unbuffered."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TEXT = "The mitochondria is the powerhouse of the cell, producing ATP for energy."

print("stage 1: raw httpx posts x3 from venv", flush=True)
import httpx

payload = {
    "model": "qwen2.5:3b-instruct",
    "prompt": "Hello world",
    "stream": False,
    "raw": True,
    "logprobs": True,
    "top_logprobs": 5,
    "num_predict": 1,
    "options": {"num_predict": 1, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0, "repeat_penalty": 1.0},
}
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=20.0) as client:
    for attempt in range(3):
        started = time.perf_counter()
        response = client.post("/api/generate", json=payload)
        print(f"stage 1 attempt {attempt + 1}: status={response.status_code} "
              f"in {time.perf_counter() - started:.2f}s", flush=True)

print("stage 2: adapter", flush=True)
from ai_sniper.infrastructure import Container, Settings  # noqa: E402

container = Container(Settings.from_env())
started = time.perf_counter()
container.build()
print(f"stage 2a: built in {time.perf_counter() - started:.1f}s", flush=True)

for role in ("performer", "observer"):
    model = getattr(container, role)
    started = time.perf_counter()
    stats = model.next_token_stats("Mitochondria are tiny organelles inside cells.")
    print(f"stage 2b {role}: {len(stats)} positions in {time.perf_counter() - started:.1f}s", flush=True)
print("done", flush=True)
