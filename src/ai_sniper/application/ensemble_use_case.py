"""Ensemble use case: run every layer inspector, then score the raw floats."""

from __future__ import annotations

from dataclasses import dataclass

from ai_sniper.domain.ensemble import EnsembleScorer
from ai_sniper.domain.layer1 import DetectionMethod


@dataclass(frozen=True)
class EnsembleResult:
    ai_likelihood: float
    verdict: str
    layer_scores: dict[str, float]


class InspectEnsembleUseCase:
    """Runs all active inspectors and passes their raw floats to the scorer."""

    def __init__(self, methods: dict[str, DetectionMethod], scorer: EnsembleScorer) -> None:
        if not methods:
            raise ValueError("ensemble needs at least one method")
        self._methods = dict(methods)
        self._scorer = scorer

    def execute(self, text: str) -> EnsembleResult:
        layer_scores: dict[str, float] = {}
        for name, method in self._methods.items():
            try:
                layer_scores[name] = method.inspect(text)
            except Exception:  # noqa: BLE001 - a dead layer must never 500 the ensemble
                continue
        if not layer_scores:
            raise ValueError("all layer methods failed; refusing to score the ensemble")
        score = self._scorer.evaluate(layer_scores)
        return EnsembleResult(
            ai_likelihood=score.ai_likelihood,
            verdict=score.verdict,
            layer_scores=layer_scores,
        )
