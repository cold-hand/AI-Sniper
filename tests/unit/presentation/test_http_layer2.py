import pytest

from fastapi.testclient import TestClient

from ai_sniper.application import EnsembleResult, InspectResult
from ai_sniper.main import create_app
from ai_sniper.infrastructure import Settings


class FakeUseCase:
    def __init__(self, result: InspectResult) -> None:
        self._result = result
        self.calls: list[tuple[str, str | None]] = []

    def execute(self, text: str, method: str | None = None) -> InspectResult:
        self.calls.append((text, method))
        return self._result


class FakeEnsembleUseCase:
    def __init__(self, result: EnsembleResult) -> None:
        self._result = result
        self.calls: list[str] = []

    def execute(self, text: str) -> EnsembleResult:
        self.calls.append(text)
        return self._result


class FakeRegistry:
    def __init__(self) -> None:
        self._methods = ["perplexity", "cross_perplexity", "binoculars", "desklib"]

    def get(self, name: str):
        raise RuntimeError("not used in route tests")

    def names(self) -> list[str]:
        return list(self._methods)

    def default_name(self) -> str:
        return "binoculars"


class FakeContainer:
    built = True

    def __init__(self, use_case=None, ensemble=None) -> None:
        self.use_case = use_case
        self.ensemble_use_case = ensemble
        self.registry = FakeRegistry()

    def build(self) -> None:  # pragma: no cover
        raise AssertionError("lifespan must not rebuild a pre-built container")


def make_app(container=FakeContainer()):
    return create_app(settings=Settings(), container=container)  # type: ignore[arg-type]


def make_ensemble_result():
    return EnsembleResult(
        ai_likelihood=88.4,
        verdict="likely",
        layer_scores={"binoculars": 1.1412, "desklib": 4.18},
    )


def test_layer2_inspect_defaults_to_desklib():
    use_case = FakeUseCase(InspectResult(method="desklib", score=4.18))
    client = TestClient(make_app(container=FakeContainer(use_case=use_case)))
    response = client.post("/layer2/inspect", json={"text": "some text"})
    assert response.status_code == 200
    assert response.json() == {"method": "desklib", "score": 4.18}
    assert use_case.calls == [("some text", "desklib")]


def test_layer2_inspect_forwards_method_override():
    use_case = FakeUseCase(InspectResult(method="binoculars", score=1.0))
    client = TestClient(make_app(container=FakeContainer(use_case=use_case)))
    response = client.post("/layer2/inspect", json={"text": "t", "method": "binoculars"})
    assert response.status_code == 200
    assert response.json() == {"method": "binoculars", "score": 1.0}
    assert use_case.calls == [("t", "binoculars")]


def test_ensemble_inspect_returns_calibrated_payload():
    ensemble = FakeEnsembleUseCase(make_ensemble_result())
    client = TestClient(make_app(container=FakeContainer(ensemble=ensemble)))
    response = client.post("/ensemble/inspect", json={"text": "some text"})
    assert response.status_code == 200
    # FakeContainer has no layer-4 document_use_case: classic ensemble runs and
    # the response carries the optional layer-4 fields as nulls.
    assert response.json() == {
        "ai_likelihood": 88.4,
        "verdict": "likely",
        "layer_scores": {"binoculars": 1.1412, "desklib": 4.18},
        "estimated_ai_share": None,
        "sentence_scores": None,
        "window_config": None,
        "review_policy": None,
        "judge_reasoning": None,
    }
    assert ensemble.calls == ["some text"]


def test_ensemble_inspect_forwards_errors():
    from ai_sniper.domain.layer1 import InsufficientTextError

    class BoomEnsemble:
        def execute(self, text: str) -> EnsembleResult:
            raise InsufficientTextError("too short")

    class EnsembleRegistry(FakeRegistry):
        pass

    client = TestClient(make_app(container=FakeContainer(ensemble=BoomEnsemble())))
    response = client.post("/ensemble/inspect", json={"text": "x"})
    assert response.status_code == 422
    assert "too short" in response.json()["detail"]


def test_methods_listing_includes_desklib():
    client = TestClient(make_app(container=FakeContainer()))
    response = client.get("/layer1/methods")
    assert response.status_code == 200
    body = response.json()
    assert body["methods"] == ["perplexity", "cross_perplexity", "binoculars", "desklib"]
    assert body["default"] == "binoculars"


def test_layer2_requires_text():
    client = TestClient(make_app(container=FakeContainer()))
    assert client.post("/layer2/inspect", json={}).status_code == 422
    assert client.post("/ensemble/inspect", json={}).status_code == 422
