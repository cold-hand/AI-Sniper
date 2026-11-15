import math

import pytest

from ai_sniper.domain.ensemble import EnsembleScore, LogisticEnsembleScorer, verdict_for

SCORER = LogisticEnsembleScorer(
    bias=9.6,
    weights={"desklib": 1.0, "binoculars": -8.0},
    feature_order=["desklib", "binoculars"],
)


def test_score_applies_bias_plus_weighted_sum_then_sigmoid_times_100():
    scores = {"desklib": 4.25, "binoculars": 1.14}
    z = 9.6 + 1.0 * 4.25 - 8.0 * 1.14
    expected = 100.0 / (1.0 + math.exp(-z))
    result = SCORER.evaluate(scores)
    assert result.ai_likelihood == pytest.approx(expected)


def test_evaluate_returns_verdict_alongside_likelihood():
    result = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.14})
    assert isinstance(result, EnsembleScore)
    assert result.verdict == verdict_for(result.ai_likelihood)


def test_binoculars_negative_weight_means_higher_b_is_less_ai():
    low_b = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.0})
    high_b = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.4})
    assert low_b.ai_likelihood > high_b.ai_likelihood


def test_desklib_positive_weight_means_higher_logit_is_more_ai():
    low_logit = SCORER.evaluate({"desklib": 2.0, "binoculars": 1.14})
    high_logit = SCORER.evaluate({"desklib": 6.0, "binoculars": 1.14})
    assert high_logit.ai_likelihood > low_logit.ai_likelihood


def test_missing_features_contribute_zero_for_graceful_degradation():
    # A layer that failed at runtime (e.g. the llm judge cannot reach Ollama)
    # is omitted from layer_scores; the ensemble degrades instead of 500-ing.
    result = SCORER.evaluate({"desklib": 4.25})
    baseline = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.14})
    # binoculars' negative weight dropped out -> z shifts up -> higher score.
    assert result.ai_likelihood > baseline.ai_likelihood


def test_extra_keys_are_ignored():
    base = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.14})
    with_extra = SCORER.evaluate({"desklib": 4.25, "binoculars": 1.14, "unknown": 55.0})
    assert with_extra.ai_likelihood == base.ai_likelihood


def test_all_features_missing_scores_bias_only():
    assert SCORER.evaluate({}).ai_likelihood == pytest.approx(100.0 / (1.0 + math.exp(-9.6)))


def test_extreme_scores_do_not_overflow():
    hot = SCORER.evaluate({"desklib": 1e9, "binoculars": 0.0})
    cold = SCORER.evaluate({"desklib": -1e9, "binoculars": 0.0})
    assert hot.ai_likelihood == 100.0
    assert cold.ai_likelihood == 0.0


def test_bias_only_model_is_allowed():
    scorer = LogisticEnsembleScorer(bias=0.0, weights={}, feature_order=[])
    result = scorer.evaluate({})
    assert result.ai_likelihood == 50.0


@pytest.mark.parametrize(
    ("percent", "expected"),
    [
        (0.0, "unlikely"),
        (34.9, "unlikely"),
        (35.0, "uncertain"),
        (50.0, "uncertain"),
        (65.0, "uncertain"),
        (65.1, "likely"),
        (100.0, "likely"),
    ],
)
def test_verdict_bands(percent: float, expected: str):
    assert verdict_for(percent) == expected
