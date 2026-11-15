"""Deterministic ASCII punctuation normalization for layer scoring.

desklib's classifier is punctuation-trained and shifts materially on
typographic characters (an em-dash or a curly apostrophe can move a logit by
more than a point). Layer 2 therefore always scores ASCII-normalized text.
The mapping is a pure, total, idempotent string transform - raw text is never
rewritten anywhere, so layer-3 stylometry (e.g. em-dash density) still sees
the original string.
"""

from __future__ import annotations

from ai_sniper.domain.layer1 import DetectionMethod

_ASCII_MAP = str.maketrans(
    {
        "\u2019": "'",  # right single quotation mark -> apostrophe
        "\u2018": "'",  # left single quotation mark -> apostrophe
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u2014": "--",  # em-dash
    }
)


def normalize_to_ascii_punctuation(text: str) -> str:
    """Deterministically map typographic punctuation to ASCII equivalents."""
    return text.translate(_ASCII_MAP)


class AsciiNormalizedMethod(DetectionMethod):
    """Decorates a DetectionMethod so it scores the normalized text.

    The caller's string is never mutated - the decorator normalizes a copy
    on the way in and returns the inner method's float unchanged.
    """

    def __init__(self, inner: DetectionMethod, *, normalizer=normalize_to_ascii_punctuation) -> None:
        self._inner = inner
        self._normalizer = normalizer

    def inspect(self, text: str) -> float:
        return self._inner.inspect(self._normalizer(text))
