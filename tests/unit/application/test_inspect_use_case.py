"""Unit tests for the inspect-text use case (application layer)."""

import pytest

from ai_sniper.application import (
    InspectResult,
    InspectTextUseCase,
    MethodRegistry,
    UnknownMethodError,
)
from ai_sniper.domain.layer1 import DetectionMethod, InsufficientTextError


class FakeMethod(DetectionMethod):
    def __init__(self, score: float) -> None:
        self._score = score
        self.calls: list[str] = []

    def inspect(self, text: str) -> float:
        self.calls.append(text)
        return self._score


class FakeRegistry(MethodRegistry):
    def __init__(self, methods: dict[str, DetectionMethod], default: str) -> None:
        self._methods = dict(methods)
        self._default = default

    def get(self, name: str) -> DetectionMethod:
        try:
            return self._methods[name]
        except KeyError:
            raise UnknownMethodError(name)

    def names(self) -> list[str]:
        return list(self._methods)

    def default_name(self) -> str:
        return self._default


def build_registry() -> FakeRegistry:
    return FakeRegistry(
        {"binoculars": FakeMethod(0.73), "perplexity": FakeMethod(2.2)},
        default="binoculars",
    )


def inspect_result(result: object) -> tuple[str, float]:
    assert isinstance(result, InspectResult)
    return result.method, result.score


def test_default_method_is_used_when_none_given():
    result = InspectTextUseCase(build_registry()).execute("Dr. Capy Cosmos ...")
    assert inspect_result(result) == ("binoculars", 0.73)


def test_requested_method_name_is_honoured():
    result = InspectTextUseCase(build_registry()).execute("text", method="perplexity")
    assert inspect_result(result) == ("perplexity", 2.2)


def test_unknown_method_raises():
    use_case = InspectTextUseCase(build_registry())
    with pytest.raises(UnknownMethodError):
        use_case.execute("text", method="detectgpt")


def test_blank_text_is_rejected_before_touching_methods():
    registry = build_registry()
    use_case = InspectTextUseCase(registry)
    with pytest.raises(InsufficientTextError):
        use_case.execute("   ")
    assert registry.get("binoculars").calls == []  # type: ignore[attr-defined]


def test_result_score_is_float():
    registry = FakeRegistry({"binoculars": FakeMethod(1)}, default="binoculars")
    result = InspectTextUseCase(registry).execute("text")
    assert inspect_result(result)[1] == 1.0
