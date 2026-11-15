"""Pure math for the layer-1 Binoculars metrics (arXiv:2401.12070).

Functions operate on domain value objects only - no I/O, no frameworks.
Per the paper, perplexity metrics are reported in log scale (average
negative log-probability, i.e. log-perplexity) and the Binoculars score is
the ratio of the two log-scale metrics.
"""

import math

from .errors import InsufficientTextError
from .stats import TokenObservation


def mean_negative_log_prob(stats: list[TokenObservation]) -> float:
    """Average per-token NLL of the actual next tokens (the log-PPL series).

    Positions whose actual token fell outside the model's top-k support use
    the model's tail floor as the bound estimate.
    """
    if not stats:
        raise InsufficientTextError("need at least one scored position")
    total = 0.0
    for obs in stats:
        log_prob = obs.actual_logprob if obs.actual_logprob is not None else obs.tail_floor
        total += -log_prob
    return total / len(stats)


def mean_cross_negative_log_prob(
    observer: list[TokenObservation], performer: list[TokenObservation]
) -> float:
    """Average over positions of ``-sum_v p_observer(v) log p_performer(v)``.

    Per Eq. 3 and the reference implementation, the observer's distribution
    supplies the weights and the performer's distribution the log-probabilities.
    Serving backends that only expose top-k candidates force one documented
    approximation: the observer's support is truncated to its top-k (with the
    weight mass renormalized over that support), and performer log-probabilities
    are taken from the performer's top-k or fall back to the performer's tail
    floor when a candidate is unseen.
    """
    if not observer or not performer:
        raise InsufficientTextError("need at least one scored position in each series")
    if len(observer) != len(performer):
        raise ValueError("observer and performer series must be aligned")
    total = 0.0
    for obs, perf in zip(observer, performer):
        total += _position_cross_entropy(obs, perf)
    return total / len(observer)


def binoculars_ratio(log_ppl: float, log_x_ppl: float) -> float:
    """B = log-PPL / log-X-PPL; lower (under threshold) means likely AI-generated."""
    if log_x_ppl <= 0.0:
        raise ZeroDivisionError("cross-perplexity must be positive")
    return log_ppl / log_x_ppl


def _position_cross_entropy(obs: TokenObservation, perf: TokenObservation) -> float:
    """Cross-entropy at one position: observer-weighted NLL over performer log-probs."""
    if not obs.ranked:
        raise InsufficientTextError("observer position has an empty support")
    raw_weights = [_prob_of(log_prob) for _, log_prob in obs.ranked]
    mass = sum(raw_weights)
    performer_scores = dict(perf.ranked)
    cross = 0.0
    for (token_id, _obs_log_prob), raw_weight in zip(obs.ranked, raw_weights):
        weight = raw_weight / mass
        perf_log_prob = performer_scores.get(token_id, perf.tail_floor)
        cross += weight * (-perf_log_prob)
    return cross


def _prob_of(log_prob: float) -> float:
    return math.exp(log_prob)
