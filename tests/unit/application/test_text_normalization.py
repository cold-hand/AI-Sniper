import pytest

from ai_sniper.application.text_normalization import (
    AsciiNormalizedMethod,
    normalize_to_ascii_punctuation,
)
from ai_sniper.domain.layer1 import DetectionMethod


def test_maps_typographic_punctuation_to_ascii():
    assert normalize_to_ascii_punctuation("\u2019") == "'"
    assert normalize_to_ascii_punctuation("\u2018") == "'"
    assert normalize_to_ascii_punctuation("\u201c") == '"'
    assert normalize_to_ascii_punctuation("\u201d") == '"'
    assert normalize_to_ascii_punctuation("\u2014") == "--"


def test_leaves_other_text_untouched():
    sample = "don't \"worry\" about ellipses... or hyphens - they stay"
    assert normalize_to_ascii_punctuation(sample) == sample


def test_thorns_paragraph_style_string():
    raw = "didn\u2019t crack; it whispered\u2014a cadence\u2014staring\u2014and speaking\u2014back."
    normalized = normalize_to_ascii_punctuation(raw)
    assert normalized == "didn't crack; it whispered--a cadence--staring--and speaking--back."


def test_normalization_is_idempotent():
    raw = "mixed \u2019\u201c\u201d\u2014\u2018 text"
    once = normalize_to_ascii_punctuation(raw)
    assert normalize_to_ascii_punctuation(once) == once


def test_empty_string_stays_empty():
    assert normalize_to_ascii_punctuation("") == ""


class RecordingInner(DetectionMethod):
    def __init__(self, score: float) -> None:
        self._score = score
        self.sent: list[str] = []

    def inspect(self, text: str) -> float:
        self.sent.append(text)
        return self._score


def test_decorator_passes_normalized_text_to_the_inner_method():
    inner = RecordingInner(1.20)
    wrapped = AsciiNormalizedMethod(inner)
    score = wrapped.inspect("curly \u2019 quote \u2014 dash")
    assert score == 1.20
    assert inner.sent == ["curly ' quote -- dash"]


def test_decorator_does_not_mutate_caller_text():
    inner = RecordingInner(0.0)
    wrapped = AsciiNormalizedMethod(inner)
    raw = "text \u2014 with dashes"
    wrapped.inspect(raw)
    assert raw == "text \u2014 with dashes"  # raw preserved for layer-3 stylometry


def test_decorator_is_a_detection_method():
    assert isinstance(AsciiNormalizedMethod(RecordingInner(0.0)), DetectionMethod)
