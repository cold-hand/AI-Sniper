"""Wilson score interval for a binomial proportion, 95% by default (z = 1.96)."""

from __future__ import annotations

import math

# Standard two-sided 95% normal quantite (matches textbook Wilson examples).
Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson score interval (lower, upper) for successes/total.

    Wilson, E. B. (1927): (p + z^2/2n +- z*sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n),
    clamped to [0, 1]. Preferred over the normal approximation at small n and
    extreme proportions.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must be within [0, total]")
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    spread = (z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))) / denom
    if successes == 0:
        return (0.0, min(1.0, center + spread))
    if successes == total:
        return (max(0.0, center - spread), 1.0)
    return (max(0.0, center - spread), min(1.0, center + spread))


def wilson_pct(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson interval in percentage points (for report tables)."""
    low, high = wilson_interval(successes, total, z)
    return (low * 100.0, high * 100.0)
