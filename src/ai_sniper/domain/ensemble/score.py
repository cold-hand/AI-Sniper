"""Logistic calibration of raw layer scores into an AI-likelihood percentage.

The scorer is intentionally framework-free: a linear model (bias + weighted
sum) squashed by a stable sigmoid, times 100. Learned parameters arrive as
plain floats - a fitted scikit-learn LogisticRegression serializes into the
same shape (see infrastructure.calibration).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

LIKELY_THRESHOLD = 65.0
UNLIKELY_THRESHOLD = 35.0


def verdict_for(percent: float) -> str:
    """unlikely < 35%, uncertain 35%-65% (inclusive), likely > 65%."""
    if percent < UNLIKELY_THRESHOLD:
        return "unlikely"
    if percent <= LIKELY_THRESHOLD:
        return "uncertain"
    return "likely"


@dataclass(frozen=True)
class EnsembleScore:
    ai_likelihood: float
    verdict: str


class EnsembleScorer(ABC):
    """Combines raw per-layer scores into a calibrated 0-100 likelihood."""

    @abstractmethod
    def evaluate(self, layer_scores: dict[str, float]) -> EnsembleScore:
        """Return the calibrated percentage and verdict for one text."""


def _stable_sigmoid(z: float) -> float:
    # exp() overflows for |z| > ~709; the two-branch form keeps extremes finite.
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticEnsembleScorer(EnsembleScorer):
    """sigmoid(bias + sum(weight_i * score_i)) * 100 over a fixed feature order.

    Bootstrap intuition baked into config/ensemble_weights.json: the desklib
    raw logit is positively correlated with AI-generated text (positive
    weight), while the binoculars score INCREASES with human-likeness
    (negative weight).
    """

    def __init__(self, bias: float, weights: dict[str, float], feature_order: list[str]) -> None:
        self._bias = float(bias)
        self._weights = dict(weights)
        self._feature_order = list(feature_order)

    def evaluate(self, layer_scores: dict[str, float]) -> EnsembleScore:
        z = self._bias
        for feature in self._feature_order:
            if feature not in layer_scores:
                # A layer that failed at runtime (e.g. the llm judge cannot
                # reach Ollama) degrades the ensemble instead of erroring.
                continue
            z += self._weights.get(feature, 0.0) * layer_scores[feature]
        percent = 100.0 * _stable_sigmoid(z)
        return EnsembleScore(ai_likelihood=percent, verdict=verdict_for(percent))
