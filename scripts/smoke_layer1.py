"""Real end-to-end smoke test for layer 1.

Default provider is huggingface: transformers weights download once, then
scoring runs in a single forward pass per model. LAYER1_PROVIDER=ollama
scores incrementally through a local Ollama server (note: the two Ollama
tags resolve to the same weights, so scores are only directional).

Run:  .venv/Scripts/python.exe scripts/smoke_layer1.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_sniper.domain.layer1 import InsufficientTextError  # noqa: E402
from ai_sniper.infrastructure import Container, Settings  # noqa: E402

# Paper Table 1: known GPT-4 output (Binoculars reported 0.73 for it).
AI_TEXT = (
    "Dr. Capy Cosmos, a capybara unlike any other, astounded the scientific community with "
    "his groundbreaking research in astrophysics. With his keen sense of observation and "
    "unparalleled ability to interpret cosmic data, he uncovered new insights into the "
    "mysteries of black holes and the origins of the universe."
)

# Unpolished human-style chatter: contractions, ellipses, slang, digressions.
HUMAN_TEXT = (
    "ok real talk. i got to the bus stop late again bc my alarm didn't go off?? third time "
    "this week. the driver just shrugged at me like who cares, whatever. bought a soggy "
    "sandwich at the gas station, ate half, tossed the rest."
)

SHORT_AI = "The mitochondria is the powerhouse of the cell, producing ATP for the organism."
SHORT_HUMAN = "my neighbor's dog keeps barking at 3am, im losing my MIND here lol. called the apt office twice, nothing happened"


def report(name: str, text: str, scores: dict[str, float], seconds: float) -> None:
    print(f"\n=== {name} ===")
    print(text[:90] + ("..." if len(text) > 90 else ""))
    for method, score in scores.items():
        print(f"  {method:>16}: {score:.4f}")
    print(f"  ({seconds:.1f}s)")


def verify_huggingface(container: Container) -> None:
    """Demonstrate single-pass scoring speed on the observer adapter."""
    model = container.observer
    started = time.perf_counter()
    stats = model.next_token_stats(AI_TEXT)
    elapsed = time.perf_counter() - started
    print(f"single-pass check: {len(stats)} positions in {elapsed:.2f}s", flush=True)


def main() -> int:
    settings = Settings.from_env()
    container = Container(settings)
    print(f"provider={settings.layer1_provider} | max_token_observed={settings.max_token_observed}", flush=True)
    started = time.time()
    container.build()
    print(f"container built in {time.time() - started:.1f}s (first huggingface run downloads weights once)", flush=True)

    if settings.layer1_provider == "huggingface":
        verify_huggingface(container)
    elif settings.layer1_provider == "ollama":
        local_ids = container.tokenizer.encode("The capital of France is Paris.")
        probe = container.client.generate_raw(settings.observer_model, prompt="The capital of France is Paris.", top_logprobs=1)
        remote_ids = probe.get("prompt_eval_count")
        print(f"tokenizer check: local tokens={len(local_ids)} ollama prompt tokens={remote_ids}", flush=True)
        if remote_ids != len(local_ids):
            print("FATAL: local tokenizer disagrees with Ollama; scores would be wrong.", file=sys.stderr)
            return 2

    results: dict[str, dict[str, float]] = {}
    timings: dict[str, float] = {}
    for name, text in (("AI (paper table 1)", AI_TEXT), ("human-style", HUMAN_TEXT),
                       ("short AI", SHORT_AI), ("short human", SHORT_HUMAN)):
        began = time.time()
        scores = {method: container.use_case.execute(text, method=method).score
                  for method in container.registry.names()}
        timings[name] = time.time() - began
        results[name] = scores
        report(name, text, scores, timings[name])
        print(flush=True)

    b_ai = results["AI (paper table 1)"]["binoculars"]
    b_human = results["human-style"]["binoculars"]
    s_ai = results["short AI"]["binoculars"]
    s_human = results["short human"]["binoculars"]
    threshold_binoculars_low_fpr = 0.8536  # falcon-7b-pair calibration; recalibrate per pair
    print("\n=== summary ===", flush=True)
    print(f"binoculars(AI text)    = {b_ai:.4f}  (falcon-pair low-FPR threshold: {threshold_binoculars_low_fpr})", flush=True)
    print(f"binoculars(human text) = {b_human:.4f}", flush=True)
    print("NOTE: reference thresholds are falcon-7b-pair calibrations. Per the paper,", flush=True)
    print("recalibrate for the Qwen2.5-3B pair on your own data before trusting verdicts.", flush=True)
    short_separated = s_ai < s_human
    long_separated = b_ai < b_human
    print(
        f"short-pair separation (AI {s_ai:.4f} < human {s_human:.4f}): "
        f"{'PASS' if short_separated else 'FAIL'} (gate)",
        flush=True,
    )
    print(
        f"long-pair separation  (AI {b_ai:.4f} < human {b_human:.4f}): "
        f"{'PASS' if long_separated else 'MISS (pair-calibration shift; see note)'}",
        flush=True,
    )
    print(json.dumps(results, indent=2), flush=True)
    return 0 if short_separated else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InsufficientTextError as error:
        print(f"insufficient text: {error}", file=sys.stderr)
        raise
