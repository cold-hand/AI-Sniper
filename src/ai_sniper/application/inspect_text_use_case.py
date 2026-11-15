"""Use case: run one layer-1 detection method over a text."""

from dataclasses import dataclass

from ai_sniper.domain.layer1 import InsufficientTextError

from .ports import MethodRegistry


@dataclass(frozen=True)
class InspectResult:
    """Outcome of an inspection: which method ran and its raw score."""

    method: str
    score: float


class InspectTextUseCase:
    """Orchestrates method lookup and scoring."""

    def __init__(self, registry: MethodRegistry) -> None:
        self._registry = registry

    def execute(self, text: str, method: str | None = None) -> InspectResult:
        """Score ``text`` with the requested (or default) method."""
        if not text or not text.strip():
            raise InsufficientTextError("text must not be blank")
        name = method if method is not None else self._registry.default_name()
        detection = self._registry.get(name)
        return InspectResult(method=name, score=float(detection.inspect(text)))
