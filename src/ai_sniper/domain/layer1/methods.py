"""The three Layer-1 methods of the Binoculars paper (arXiv:2401.12070).

Convention (paper appendix Table 3 and reference implementation): the
numerator perplexity is computed with the *performer* model (the instruct
twin) and the denominator cross-perplexity observes the performer through
the observer (the base model).
"""

from .method import DetectionMethod
from .metrics import (
    binoculars_ratio,
    mean_cross_negative_log_prob,
    mean_negative_log_prob,
)
from .ports import LanguageModelPort


class PerplexityMethod(DetectionMethod):
    """log-PPL: how surprising the text itself is to one model."""

    def __init__(self, model: LanguageModelPort) -> None:
        self._model = model

    def inspect(self, text: str) -> float:
        return mean_negative_log_prob(self._model.next_token_stats(text))


class CrossPerplexityMethod(DetectionMethod):
    """log-X-PPL: how surprising the performer's predictions are to the observer."""

    def __init__(self, observer: LanguageModelPort, performer: LanguageModelPort) -> None:
        self._observer = observer
        self._performer = performer

    def inspect(self, text: str) -> float:
        return mean_cross_negative_log_prob(
            self._observer.next_token_stats(text),
            self._performer.next_token_stats(text),
        )


class BinocularsMethod(DetectionMethod):
    """B = log-PPL / log-X-PPL; a value under the configured threshold is AI-like."""

    def __init__(self, observer: LanguageModelPort, performer: LanguageModelPort) -> None:
        self._observer = observer
        self._performer = performer

    def inspect(self, text: str) -> float:
        performer_stats = self._performer.next_token_stats(text)
        observer_stats = self._observer.next_token_stats(text)
        log_ppl = mean_negative_log_prob(performer_stats)
        log_x_ppl = mean_cross_negative_log_prob(observer_stats, performer_stats)
        return binoculars_ratio(log_ppl, log_x_ppl)
