"""Application layer: use cases and application-owned ports."""

from .errors import UnknownMethodError
from .ensemble_use_case import EnsembleResult, InspectEnsembleUseCase
from .inspect_text_use_case import InspectResult, InspectTextUseCase
from .ports import MethodRegistry

__all__ = [
    "EnsembleResult",
    "InspectEnsembleUseCase",
    "InspectResult",
    "InspectTextUseCase",
    "MethodRegistry",
    "UnknownMethodError",
]
