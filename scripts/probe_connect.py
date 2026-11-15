"""Isolate the ~15s connect penalty: raw socket vs httpx, with reuse tests."""

from __future__ import annotations

import socket
import sys
import time

print("stage A: raw socket connect x3 to 127.0.0.1:11434", flush=True)
for attempt in range(3):
    started = time.perf_counter()
    with socket.create_connection(("127.0.0.1", 11434), timeout=30):
        pass
    print(f"  socket {attempt + 1}: {time.perf_counter() - started:.2f}s", flush=True)

print("stage B: httpx posts spaced 6s apart (default keepalive_expiry=5s)", flush=True)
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
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=30.0) as client:
    for attempt in range(3):
        started = time.perf_counter()
        response = client.post("/api/generate", json=payload)
        print(f"  spaced post {attempt + 1}: status={response.status_code} "
              f"in {time.perf_counter() - started:.2f}s", flush=True)
        time.sleep(6)

print("stage C: httpx with keepalive_expiry=120, posts spaced 6s apart", flush=True)
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=30.0, keepalive_expiry=120.0) as client:
    for attempt in range(3):
        started = time.perf_counter()
        response = client.post("/api/generate", json=payload)
        print(f"  kept post {attempt + 1}: status={response.status_code} "
              f"in {time.perf_counter() - started:.2f}s", flush=True)
        time.sleep(6)
print("done", flush=True)
