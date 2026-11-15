"""Deterministic stylometric AI-trope scoring (pure domain, zero deps).

Layer 3 catches stylized AI fiction and rhetorical trope patterns that the
statistical layers (binoculars, desklib) miss on long narrative prose. The
score combines:

1. Punctuation & rhetorical density - em-dashes (``—`` or ``--``), semicolons
   and dramatic contrast markers per 100 words.
2. Sentence-length uniformity - inverse coefficient of variation of sentence
   word counts (uniform ~20-30 word rhythmic pacing is an LLM fingerprint).

The inspector receives the RAW text (never ASCII-normalized): em-dash
density is itself a signal for layer-3 stylometry.

Bounded [0.0, 10.0]; deterministic; safe on empty/short texts.
"""

from __future__ import annotations

import math
import re

from ai_sniper.domain.layer1 import DetectionMethod

DEFAULT_DASH_WEIGHT = 0.6
DEFAULT_SEMI_WEIGHT = 0.4
DEFAULT_MARKER_WEIGHT = 1.5
DEFAULT_UNIFORMITY_WEIGHT = 3.0
MAX_SCORE = 10.0

# Contrast / trope markers (case-insensitive). The typographic apostrophe
# variant is included so RAW text with U+2019 still matches.
MARKER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bnot just\b",
        r"\bwasn['\u2019]t that\b",
        r"\bonly to find\b",
        r"\brealized the real\b",
        r"\brealised the real\b",
    )
)

_SENTENCE_SPLIT = re.compile(r"[.!?]+")
_WORD_SPLIT = re.compile(r"\S+")


def _count_markers(text: str) -> int:
    return sum(len(pattern.findall(text)) for pattern in MARKER_PATTERNS)


def _sentence_uniformity(text: str) -> float:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text)]
    counts = [len(part.split()) for part in parts if part]
    if not counts:
        return 0.0
    mean = sum(counts) / len(counts)
    if mean <= 0.0:
        return 0.0
    variance = sum((count - mean) ** 2 for count in counts) / len(counts)
    std = math.sqrt(variance)
    return 1.0 - min(std / mean, 1.0)


class StylometryMethod(DetectionMethod):
    """Composite stylometric AI-trope score in [0.0, 10.0]; 10 = most AI-like."""

    def __init__(
        self,
        *,
        dash_weight: float = DEFAULT_DASH_WEIGHT,
        semi_weight: float = DEFAULT_SEMI_WEIGHT,
        marker_weight: float = DEFAULT_MARKER_WEIGHT,
        uniformity_weight: float = DEFAULT_UNIFORMITY_WEIGHT,
    ) -> None:
        self._dash_weight = float(dash_weight)
        self._semi_weight = float(semi_weight)
        self._marker_weight = float(marker_weight)
        self._uniformity_weight = float(uniformity_weight)

    def inspect(self, text: str) -> float:
        words = len(_WORD_SPLIT.findall(text))
        if words == 0:
            return 0.0

        per_hundred = 100.0 / words
        dash_count = text.count("\u2014") + text.count("--")
        semi_count = text.count(";")
        marker_count = _count_markers(text)

        punct_term = (
            self._dash_weight * dash_count * per_hundred
            + self._semi_weight * semi_count * per_hundred
            + self._marker_weight * marker_count * per_hundred
        )
        score = punct_term + self._uniformity_weight * _sentence_uniformity(text)
        return min(max(score, 0.0), MAX_SCORE)
