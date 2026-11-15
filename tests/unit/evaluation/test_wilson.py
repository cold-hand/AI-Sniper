"""Tests for the Wilson score interval."""

import pytest

from src.ai_sniper.evaluation.wilson import Z_95, wilson_interval, wilson_pct


def test_textbook_mid_interval() -> None:
    # Wilson (1927) worked example, n=10, x=5, z=1.96: [0.2366, 0.7634].
    low, high = wilson_interval(5, 10, z=1.959964)
    assert low == pytest.approx(0.2366, abs=2e-4)
    assert high == pytest.approx(0.7634, abs=2e-4)


def test_zero_successes_interval_touches_zero() -> None:
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2776, abs=2e-4)


def test_all_successes_interval_touches_one() -> None:
    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert low == pytest.approx(0.7224, abs=2e-4)


def test_interval_wider_than_extremes_and_contains_point() -> None:
    low, high = wilson_interval(7, 12)
    p = 7 / 12
    assert low < p < high
    assert 0.0 <= low < high <= 1.0


def test_z_95_is_standard_quantite() -> None:
    assert Z_95 == pytest.approx(1.96, abs=5e-3)


def test_pct_conversion() -> None:
    low, high = wilson_pct(1, 10)
    plow, phigh = wilson_interval(1, 10)
    assert (low, high) == (plow * 100.0, phigh * 100.0)


@pytest.mark.parametrize("successes,total", [(0, 0), (-1, 10), (11, 10)])
def test_invalid_inputs_raise(successes: int, total: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, total)
