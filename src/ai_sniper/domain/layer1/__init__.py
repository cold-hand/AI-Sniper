"""Layer 1: Binoculars zero-shot detection (arXiv:2401.12070)."""

from .errors import InsufficientTextError
from .method import DetectionMethod
from .methods import BinocularsMethod, CrossPerplexityMethod, PerplexityMethod
from .metrics import binoculars_ratio, mean_cross_negative_log_prob, mean_negative_log_prob
from .ports import LanguageModelPort
from .stats import TokenObservation

__all__ = [
    "BinocularsMethod",
    "CrossPerplexityMethod",
    "DetectionMethod",
    "InsufficientTextError",
    "LanguageModelPort",
    "PerplexityMethod",
    "TokenObservation",
    "binoculars_ratio",
    "mean_cross_negative_log_prob",
    "mean_negative_log_prob",
]
