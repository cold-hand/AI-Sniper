"""Prove the keep-alive-close hypothesis: 7 pooled posts vs 7 Connection:close posts."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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

print("part 1: 7 consecutive posts on ONE pooled connection (no Connection:close)", flush=True)
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=12.0) as client:
    for attempt in range(1, 8):
        started = time.perf_counter()
        try:
            response = client.post("/api/generate", json=payload)
            result = response.status_code
        except httpx.HTTPError as exc:
            result = type(exc).__name__
        print(f"  pooled post {attempt}: {result} in {time.perf_counter() - started:.2f}s", flush=True)

print("part 2: 7 consecutive posts with Connection: close", flush=True)
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=12.0) as client:
    for attempt in range(1, 8):
        started = time.perf_counter()
        try:
            response = client.post("/api/generate", json=payload, headers={"Connection": "close"})
            result = response.status_code
        except httpx.HTTPError as exc:
            result = type(exc).__name__
        print(f"  close post {attempt}: {result} in {time.perf_counter() - started:.2f}s", flush=True)
print("done", flush=True)
