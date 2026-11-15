"""Unit tests for the in-memory method registry (infrastructure)."""

import pytest

from ai_sniper.application import MethodRegistry, UnknownMethodError
from ai_sniper.domain.layer1 import DetectionMethod, PerplexityMethod
from ai_sniper.infrastructure import InMemoryMethodRegistry


class StubModel:
    def next_token_stats(self, text: str):
        return []


def test_registry_implements_application_port():
    registry: MethodRegistry = InMemoryMethodRegistry(
        methods=[("perplexity", PerplexityMethod(model=StubModel()))],  # type: ignore[arg-type]
        default_name="perplexity",
    )
    assert registry.names() == ["perplexity"]
    assert isinstance(registry.get("perplexity"), DetectionMethod)


def test_names_preserve_registration_order():
    registry = InMemoryMethodRegistry(
        methods=[(name, PerplexityMethod(model=StubModel())) for name in ("binoculars", "cross_perplexity", "perplexity")],  # type: ignore[arg-type]
        default_name="binoculars",
    )
    assert registry.names() == ["binoculars", "cross_perplexity", "perplexity"]


def test_default_name_is_returned():
    methods = [("perplexity", PerplexityMethod(model=StubModel()))]  # type: ignore[list-item]
    registry = InMemoryMethodRegistry(methods=methods, default_name="perplexity")
    assert registry.default_name() == "perplexity"


def test_unknown_lookup_raises_application_error():
    registry = InMemoryMethodRegistry(methods=[], default_name="binoculars")
    with pytest.raises(UnknownMethodError):
        registry.get("binoculars")
