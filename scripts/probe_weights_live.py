"""Offline live probe of a calibrated ensemble_weights file (no HTTP server).

Builds the real container, scores the canonical trio through the full 6-feature
ensemble with the given weights, and prints the resulting verdicts.

Run:  .venv/Scripts/python.exe scripts/probe_weights_live.py [weights_path]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_sniper.application.ensemble_use_case import InspectEnsembleUseCase  # noqa: E402
from ai_sniper.infrastructure import Container, Settings  # noqa: E402
from ai_sniper.infrastructure.ensemble_weights import load_ensemble_weights  # noqa: E402

CAPYBARA = (
    "Dr. Capy Cosmos, a capybara unlike any other, astounded the scientific community with "
    "his groundbreaking research in astrophysics. With his keen sense of observation and "
    "unparalleled ability to interpret cosmic data, he uncovered new insights into the "
    "mysteries of black holes and the origins of the universe."
)

# In-set Thalassa fiction paragraph (the same text used in earlier live checks).
THALASSA = (
    "The Thalassa's hull sang against the reef, a low groan that Elias felt in his teeth "
    "before he heard it. Water had found its way below, inching up the bilge like something "
    "patient and patient only. He had never been just a sailor; he had been the one who kept "
    "the sea honest, and now the sea was showing him the truth. The mast leaned, the charts "
    "went dark, and the horizon kept its promises to no one."
)


def main() -> int:
    weights_path = sys.argv[1] if len(sys.argv) > 1 else "config/ensemble_weights.json"
    with Path(weights_path).open(encoding="utf-8") as handle:
        weights = json.load(handle)
    print(f"weights: {weights_path}")
    print(
        "bias=%.4f | %s" % (
            weights.get("bias", float("nan")),
            ", ".join(f"{name}={w:+.4f}" for name, w in weights.get("weights", {}).items()),
        ),
        flush=True,
    )

    settings = Settings()
    container = Container(settings, ensemble_loader=lambda _settings: load_ensemble_weights(Path(weights_path)))
    container.build()
    use_case = container.ensemble_use_case

    probes = {
        "capybara-gpt4-card (ai, in-set)": CAPYBARA,
        "thalassa-fiction (ai, in-set)": THALASSA,
        "human-chat-casual": (
            "ok real talk. i got to the bus stop late again bc my alarm didn't go off?? third time "
            "this week. the driver just shrugged at me like who cares, whatever. bought a soggy "
            "sandwich at the gas station, ate half, tossed the rest."
        ),
    }
    for name, text in probes.items():
        started = time.perf_counter()
        result = use_case.execute(text=text)
        elapsed = time.perf_counter() - started
        print(
            f"{name}: ai_likelihood={result.ai_likelihood:.1f}% verdict={result.verdict} "
            f"layers={json.dumps({k: round(v, 3) for k, v in result.layer_scores.items()})} [{elapsed:.2f}s]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
