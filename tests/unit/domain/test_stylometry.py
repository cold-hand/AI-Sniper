"""Unit tests for the pure-domain stylometry inspector (layer 3)."""

import pytest

from ai_sniper.domain.layer3 import StylometryMethod


@pytest.fixture()
def method() -> StylometryMethod:
    return StylometryMethod()


def test_scores_are_bounded_between_0_and_10(method):
    for text in ("", "ok", "The mitochondria is the powerhouse of the cell, producing ATP.", " ".join(["word"] * 5000)):
        score = method.inspect(text)
        assert 0.0 <= score <= 10.0


def test_empty_text_scores_zero_without_errors(method):
    assert method.inspect("") == 0.0


def test_whitespace_only_text_scores_zero(method):
    assert method.inspect("   \n\t  ") == 0.0


def test_counts_both_em_dash_spellings_per_hundred_words(method):
    # 10 words, two em-dashes -> dash density 20/100w -> 0.6 * 20 = 12 -> clamp... use larger text
    text = " ".join(["ok"] * 100) + " — x -- y"  # 104 words? count below keeps math explicit
    words = len(text.split())
    dashes = text.count("\u2014") + text.count("--")
    expected_component = 0.6 * (dashes / words * 100.0)
    method = StylometryMethod(uniformity_weight=0.0)
    score = method.inspect(text)
    assert score == pytest.approx(min(expected_component, 10.0))


def test_semicolons_contribute_to_the_score(method):
    base = StylometryMethod(dash_weight=0.0, marker_weight=0.0, uniformity_weight=0.0)
    clean = base.inspect(" ".join(["word"] * 100))
    with_semi = base.inspect(" ".join(["word"] * 50) + "; " + " ".join(["word"] * 50))
    assert with_semi > clean


def test_contrast_markers_are_counted_case_insensitively(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, uniformity_weight=0.0)
    lower = base.inspect("it was not just the storm. it was *not just* the silence.")
    upper = base.inspect("IT WAS NOT JUST THE STORM. IT WAS *NOT JUST* THE SILENCE.")
    assert lower == pytest.approx(upper)


def test_typographic_apostrophe_markers_still_match(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, uniformity_weight=0.0)
    ascii_mark = base.inspect("it wasn't that he lied.")
    curly_mark = base.inspect("it wasn\u2019t that he lied.")
    assert ascii_mark == pytest.approx(curly_mark)
    assert ascii_mark > 0.0


def test_recognized_contrast_phrases(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, uniformity_weight=0.0)
    hits = [base.inspect("only to find it gone") > base.inspect("nothing to find here"),
            base.inspect("realized the real danger") > base.inspect("ignored every danger")]
    assert all(hits)


def test_uniform_sentences_score_higher_than_varied_ones(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, marker_weight=0.0)
    uniform = ". ".join([" ".join(["word"] * 20) for _ in range(10)]) + "."
    varied = (
        " ".join(["word"] * 3) + ". " + " ".join(["word"] * 45) + ". " + " ".join(["word"] * 9) + ". "
        + " ".join(["word"] * 60) + ". " + " ".join(["word"] * 1) + "."
    )
    assert base.inspect(uniform) > base.inspect(varied)


def test_uniformity_is_inverse_coefficient_of_variation(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, marker_weight=0.0)
    identical = base.inspect("One two three. One two three. One two three.")
    assert identical == pytest.approx(3.0)  # uniformity == 1.0 -> full uniformity weight
    assert identical < 10.0


def test_single_sentence_gets_maximum_uniformity(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, marker_weight=0.0)
    assert base.inspect("One two three.") == pytest.approx(3.0)


def test_total_score_is_clamped_at_10(method):
    text = "not just — not just; —; —; ok ok ok ok."
    for _ in range(120):
        text += " not just — ;"
    assert method.inspect(text) == 10.0


def test_is_deterministic(method):
    text = "The ice above Station Thalassa didn't crack; it whispered — a cadence of dread. Only to find silence."
    first = method.inspect(text)
    assert first == method.inspect(text)
    assert isinstance(first, float)


def test_is_a_detection_method(method):
    from ai_sniper.domain.layer1 import DetectionMethod

    assert isinstance(method, DetectionMethod)


def test_default_marker_list_covers_the_documented_tropes(method):
    base = StylometryMethod(dash_weight=0.0, semi_weight=0.0, uniformity_weight=0.0)
    for phrase in ("not just", "wasn't that", "only to find", "realized the real"):
        assert base.inspect(phrase) > 0.0
