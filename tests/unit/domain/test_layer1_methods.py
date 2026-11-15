"""Unit tests for Layer-1 Binoculars domain methods (arXiv:2401.12070).

All model-dependent behaviour is exercised through LanguageModelPort fakes
(IoC rule: no real infrastructure in unit tests). Expected values are written
as explicit formulas of the paper's definitions, not derived from the SUT.
"""

import math

import pytest

from ai_sniper.domain.layer1 import (
    BinocularsMethod,
    CrossPerplexityMethod,
    DetectionMethod,
    InsufficientTextError,
    LanguageModelPort,
    PerplexityMethod,
    TokenObservation,
    mean_cross_negative_log_prob,
    mean_negative_log_prob,
)


def observation(probs: dict[int, float], top_n: int, actual: int | None) -> TokenObservation:
    """Build a TokenObservation from a full-vocab distribution restricted to top_n."""
    ranked_ids = sorted(probs, key=lambda tid: -probs[tid])[:top_n]
    ranked = tuple((tid, math.log(probs[tid])) for tid in ranked_ids)
    actual_logprob = math.log(probs[actual]) if actual is not None and actual in ranked_ids else None
    return TokenObservation(
        ranked=ranked,
        next_token_id=actual if actual is not None else ranked[0][0],
        actual_logprob=actual_logprob,
        tail_floor=ranked[-1][1],
    )


class FakeModel(LanguageModelPort):
    """Returns canned per-position statistics keyed by text."""

    def __init__(self, positions: list[TokenObservation]):
        self._positions = positions

    def next_token_stats(self, text: str) -> list[TokenObservation]:
        return list(self._positions)


# ---------------------------------------------------------------------------
# Interface contract
# ---------------------------------------------------------------------------


def test_methods_are_detection_methods():
    for cls in (PerplexityMethod, CrossPerplexityMethod, BinocularsMethod):
        assert issubclass(cls, DetectionMethod)


def test_inspect_returns_float():
    performer = FakeModel([observation({1: 0.5, 2: 0.5}, top_n=2, actual=2)])
    observer = FakeModel([observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)])
    for method in (
        PerplexityMethod(model=performer),
        CrossPerplexityMethod(observer=observer, performer=performer),
        BinocularsMethod(observer=observer, performer=performer),
    ):
        assert isinstance(method.inspect("some text"), float)


def test_language_model_port_is_abstract():
    with pytest.raises(TypeError):
        LanguageModelPort()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Perplexity (log-PPL): mean negative log-likelihood of the actual tokens
# ---------------------------------------------------------------------------


def test_perplexity_averages_nll_of_actual_tokens():
    pos1 = observation({10: 0.5, 20: 0.25, 30: 0.125, 40: 0.0625}, top_n=4, actual=20)
    pos2 = observation({10: 0.5, 20: 0.5}, top_n=2, actual=20)
    method = PerplexityMethod(model=FakeModel([pos1, pos2]))
    expected = ((-math.log(0.25)) + (-math.log(0.5))) / 2
    assert method.inspect("text") == pytest.approx(expected)


def test_perplexity_falls_back_to_tail_floor_for_unseen_tokens():
    pos = observation({10: 0.5, 20: 0.3, 30: 0.2}, top_n=2, actual=30)
    method = PerplexityMethod(model=FakeModel([pos]))
    expected = -math.log(0.3)
    assert method.inspect("text") == pytest.approx(expected)


def test_metrics_mean_nll_helper_matches_method():
    pos1 = observation({1: 0.9, 2: 0.1}, top_n=2, actual=2)
    pos2 = observation({1: 0.6, 2: 0.4}, top_n=2, actual=1)
    stats = [pos1, pos2]
    expected = ((-math.log(0.1)) + (-math.log(0.6))) / 2
    assert mean_negative_log_prob(stats) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Cross-perplexity (log-X-PPL): observer-weighted NLL of performer tokens
# ---------------------------------------------------------------------------


def test_cross_perplexity_over_matching_supports():
    # Observer is the weighting distribution, performer supplies the log-probs
    # (faithful to Eq. 3 and the reference implementation).
    observer_pos = observation({1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}, top_n=4, actual=1)
    performer_pos = observation({1: 0.5, 2: 0.25, 3: 0.125, 4: 0.125}, top_n=4, actual=2)
    method = CrossPerplexityMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_pos]))
    expected = (
        0.4 * (-math.log(0.5))
        + 0.3 * (-math.log(0.25))
        + 0.2 * (-math.log(0.125))
        + 0.1 * (-math.log(0.125))
    )
    assert method.inspect("text") == pytest.approx(expected)


def test_cross_perplexity_renormalizes_truncated_observer_support():
    # Observer top-2 covers mass 0.9; weights must be renormalized on support
    # before being scored against the performer's log-probs.
    observer_pos = observation({1: 0.6, 2: 0.3, 3: 0.1}, top_n=2, actual=1)
    performer_pos = observation({2: 0.5, 1: 0.25}, top_n=2, actual=2)
    method = CrossPerplexityMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_pos]))
    expected = (0.6 / 0.9) * (-math.log(0.25)) + (0.3 / 0.9) * (-math.log(0.5))
    assert method.inspect("text") == pytest.approx(expected)


def test_cross_perplexity_applies_performer_tail_floor_for_unseen_tokens():
    # Observer's token 2 is outside the performer's top-2: scored at the
    # performer's tail floor.
    observer_pos = observation({1: 0.6, 2: 0.3, 9: 0.1}, top_n=2, actual=1)
    performer_pos = observation({9: 0.9, 1: 0.05}, top_n=2, actual=9)
    method = CrossPerplexityMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_pos]))
    expected = (0.6 / 0.9) * (-math.log(0.05)) + (0.3 / 0.9) * (-math.log(0.05))
    assert method.inspect("text") == pytest.approx(expected)


def test_cross_perplexity_averages_over_positions():
    o1 = observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)
    p1 = observation({1: 0.25, 2: 0.75}, top_n=2, actual=1)
    o2 = observation({1: 0.9, 2: 0.1}, top_n=2, actual=2)
    p2 = observation({1: 0.2, 2: 0.8}, top_n=2, actual=2)
    method = CrossPerplexityMethod(observer=FakeModel([o1, o2]), performer=FakeModel([p1, p2]))
    expected = (
        (0.5 * (-math.log(0.25)) + 0.5 * (-math.log(0.75)))
        + (0.9 * (-math.log(0.2)) + 0.1 * (-math.log(0.8)))
    ) / 2
    assert method.inspect("text") == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Binoculars score: B = log-PPL(performer) / log-X-PPL(observer, performer)
# ---------------------------------------------------------------------------


def test_binoculars_score_is_ratio_of_perplexity_to_cross_perplexity():
    observer_pos = observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)
    performer_pos = observation({1: 0.25, 2: 0.75}, top_n=2, actual=1)
    method = BinocularsMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_pos]))
    log_ppl = -math.log(0.25)
    log_x_ppl = 0.5 * (-math.log(0.25)) + 0.5 * (-math.log(0.75))
    assert method.inspect("text") == pytest.approx(log_ppl / log_x_ppl)


def test_binoculars_matches_paper_convention_lower_means_ai_like():
    # A token the performer itself finds probable (actual == its argmax) drives
    # log-PPL down; cross-perplexity stays comparatively high -> B < 1.
    observer_pos = observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)
    performer_pos = observation({1: 0.999, 2: 0.001}, top_n=2, actual=1)
    method = BinocularsMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_pos]))
    b_confident = method.inspect("text")

    performer_surprised = observation({1: 0.001, 2: 0.999}, top_n=2, actual=1)
    method2 = BinocularsMethod(observer=FakeModel([observer_pos]), performer=FakeModel([performer_surprised]))
    b_surprised = method2.inspect("text")

    assert b_confident < b_surprised


def test_binoculars_reuses_metric_helpers():
    observer_stats = [observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)]
    performer_stats = [observation({1: 0.25, 2: 0.75}, top_n=2, actual=1)]
    observer, performer = FakeModel(observer_stats), FakeModel(performer_stats)
    method = BinocularsMethod(observer=observer, performer=performer)
    expected = mean_negative_log_prob(performer_stats) / mean_cross_negative_log_prob(observer_stats, performer_stats)
    assert method.inspect("text") == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PerplexityMethod(model=FakeModel([])),
        lambda: CrossPerplexityMethod(observer=FakeModel([]), performer=FakeModel([observation({1: 0.5}, top_n=1, actual=1)])),
        lambda: CrossPerplexityMethod(observer=FakeModel([observation({1: 0.5}, top_n=1, actual=1)]), performer=FakeModel([])),
        lambda: BinocularsMethod(observer=FakeModel([]), performer=FakeModel([])),
    ],
)
def test_insufficient_text_raises_domain_error(factory):
    with pytest.raises(InsufficientTextError):
        factory().inspect("")


def test_cross_perplexity_rejects_misaligned_series():
    o = [observation({1: 0.5, 2: 0.5}, top_n=2, actual=1)]
    p = [
        observation({1: 0.5, 2: 0.5}, top_n=2, actual=1),
        observation({1: 0.5, 2: 0.5}, top_n=2, actual=1),
    ]
    with pytest.raises(ValueError, match="aligned"):
        mean_cross_negative_log_prob(o, p)
