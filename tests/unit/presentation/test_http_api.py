"""Unit tests for the HTTP presentation layer (thin controller)."""

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_sniper.application import InspectResult, UnknownMethodError
from ai_sniper.application.ports import MethodRegistry
from ai_sniper.domain.layer1 import DetectionMethod, InsufficientTextError
from ai_sniper.infrastructure.ollama import OllamaError
from ai_sniper.main import create_app
from ai_sniper.infrastructure import Settings


class FakeUseCase:
    def __init__(self, result: InspectResult | Exception):
        self._result = result
        self.calls: list[tuple[str, str | None]] = []

    def execute(self, text: str, method: str | None = None) -> InspectResult:
        self.calls.append((text, method))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class FakeRegistry(MethodRegistry):
    def __init__(self) -> None:
        self._methods = ["binoculars", "cross_perplexity", "perplexity"]

    def get(self, name: str) -> DetectionMethod:
        raise UnknownMethodError(name)

    def names(self) -> list[str]:
        return list(self._methods)

    def default_name(self) -> str:
        return "binoculars"


class FakeContainer:
    built = True  # lifespan must not rebuild pre-built fakes

    def __init__(self, use_case: FakeUseCase) -> None:
        self.use_case = use_case
        self.registry = FakeRegistry()

    def build(self) -> None:  # pragma: no cover - fakes are pre-built
        raise AssertionError("lifespan must not rebuild a pre-built container")


def make_app(use_case: FakeUseCase | None = None, *, container: FakeContainer | None = None) -> FastAPI:
    return create_app(settings=Settings(), container=container or FakeContainer(use_case))  # type: ignore[arg-type]


def test_inspect_passes_text_through_to_use_case():
    use_case = FakeUseCase(InspectResult(method="binoculars", score=0.73))
    client = TestClient(make_app(use_case))
    response = client.post("/layer1/inspect", json={"text": "Dr. Capy Cosmos ..."})
    assert response.status_code == 200
    body = response.json()
    assert body == {"method": "binoculars", "score": 0.73}
    assert use_case.calls == [("Dr. Capy Cosmos ...", None)]


def test_inspect_forwards_requested_method():
    use_case = FakeUseCase(InspectResult(method="perplexity", score=2.2))
    client = TestClient(make_app(use_case))
    response = client.post("/layer1/inspect", json={"text": "some text", "method": "perplexity"})
    assert response.status_code == 200
    assert response.json() == {"method": "perplexity", "score": 2.2}
    assert use_case.calls == [("some text", "perplexity")]


def test_inspect_requires_text():
    client = TestClient(make_app(FakeUseCase(InspectResult("binoculars", 1.0))))
    response = client.post("/layer1/inspect", json={})
    assert response.status_code == 422


def test_inspect_lists_methods():
    client = TestClient(make_app(FakeUseCase(InspectResult("binoculars", 1.0))))
    response = client.get("/layer1/methods")
    assert response.status_code == 200
    assert response.json() == {"methods": ["binoculars", "cross_perplexity", "perplexity"], "default": "binoculars"}


def test_insufficient_text_maps_to_422():
    use_case = FakeUseCase(InspectResult("binoculars", 1.0))
    use_case_result = InsufficientTextError("text must not be blank")
    failing = FakeUseCase(use_case_result)
    client = TestClient(make_app(failing))
    response = client.post("/layer1/inspect", json={"text": "  "})
    assert response.status_code == 422
    assert "text must not be blank" in response.json()["detail"]


def test_unknown_method_maps_to_400():
    client = TestClient(make_app(FakeUseCase(UnknownMethodError("detectgpt"))))
    response = client.post("/layer1/inspect", json={"text": "abc", "method": "detectgpt"})
    assert response.status_code == 400


def test_ollama_failure_maps_to_502():
    client = TestClient(make_app(FakeUseCase(OllamaError("down"))))
    response = client.post("/layer1/inspect", json={"text": "abc"})
    assert response.status_code == 502


def test_prebuilt_container_lifespan_does_not_rebuild():
    use_case = FakeUseCase(InspectResult("binoculars", 1.0))
    container = FakeContainer(use_case)
    with TestClient(make_app(container=container)) as client:  # type: ignore[call-arg]
        response = client.post("/layer1/inspect", json={"text": "x"})
    assert response.status_code == 200
