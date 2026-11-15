"""Pure domain ensemble scoring over raw layer scores (no I/O, no frameworks)."""

from .score import EnsembleScore, EnsembleScorer, LogisticEnsembleScorer, verdict_for

__all__ = ["EnsembleScore", "EnsembleScorer", "LogisticEnsembleScorer", "verdict_for"]
