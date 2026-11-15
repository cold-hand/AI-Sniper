"""Windowed document scoring: per-sentence AI probabilities and share estimate.

Pure domain port for layer 4. An infrastructure adapter turns desklib window
logits through the segment calibrator into per-sentence probabilities; this
module carries the result type plus the window-level aggregate statistics the
document model consumes (mean / p90 / std of raw window logits).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

WINDOW_LOGIT_MEAN = "window_logit_mean"
WINDOW_LOGIT_P90 = "window_logit_p90"
WINDOW_LOGIT_STD = "window_logit_std"
ESTIMATED_AI_SHARE = "estimated_ai_share"


@dataclass(frozen=True)
class SentenceScore:
    text: str
    ai_probability: float


@dataclass(frozen=True)
class WindowedDocumentResult:
    window_logits: list[float]
    sentence_scores: list[SentenceScore]
    estimated_ai_share: float
    window_config: dict

    @property
    def window_logit_mean(self) -> float:
        if not self.window_logits:
            raise ValueError("no window logits available")
        return sum(self.window_logits) / len(self.window_logits)

    @property
    def window_logit_p90(self) -> float:
        return _linear_percentile(sorted(self.window_logits), 0.9)

    @property
    def window_logit_std(self) -> float:
        if not self.window_logits:
            raise ValueError("no window logits available")
        mean = self.window_logit_mean
        variance = sum((value - mean) ** 2 for value in self.window_logits) / len(self.window_logits)
        return math.sqrt(variance)

    def document_features(self) -> dict[str, float]:
        """The four layer-4 features fed to the document model."""
        return {
            WINDOW_LOGIT_MEAN: self.window_logit_mean,
            WINDOW_LOGIT_P90: self.window_logit_p90,
            WINDOW_LOGIT_STD: self.window_logit_std,
            ESTIMATED_AI_SHARE: self.estimated_ai_share,
        }


def _linear_percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy 'linear' method semantics)."""
    if not sorted_values:
        raise ValueError("percentile of an empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


class WindowedDetectionMethod(ABC):
    """Port for methods that score windows and map results to sentences."""

    @abstractmethod
    def inspect_document(self, text: str) -> WindowedDocumentResult:
        """Return window logits, calibrated sentence scores and the AI share."""
