"""Unit tests for the ZeroGPT external-detector client + inspector (offline).

httpx.MockTransport fakes every response - no test ever touches the network.
Mirrors the Ollama judge test contract: typed errors, retry only on
transient failures, and the ensemble omission contract relies on those
errors being raised instead of guessed.
"""

import json

import httpx
import pytest

from ai_sniper.infrastructure.layer3.zerogpt import (
    DETECT_PATH,
    MAX_TEXT_CHARS,
    ZeroGptClient,
    ZeroGptInspector,
    ZeroGptResponseError,
    ZeroGptTextTooLongError,
    ZeroGptUnavailableError,
)


def make_client(handler, **kwargs) -> ZeroGptClient:
    return ZeroGptClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.zerogpt.com"),
        api_key=kwargs.pop("api_key", "k-test"),
        **kwargs,
    )


def ok_body() -> dict:
    return {"data": {"fakePercentage": 87.5, "isHuman": False, "otherAIContent": 0.0}}


def test_detect_sends_api_key_and_text_body():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["key"] = request.headers.get("ApiKey")
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json=ok_body())

    client = make_client(handler)
    assert client.detect("hello world") == ok_body()
    assert seen["path"] == DETECT_PATH
    assert seen["key"] == "k-test"
    assert seen["body"] == {"input_text": "hello world"}


def test_inspector_refuses_empty_parse_as_score():
    """Schema-drift guard: a 200 with no ingested text must not read as 0% human."""

    class StubClient:
        def detect(self, text: str) -> dict:
            return {
                "success": True,
                "data": {"fakePercentage": 0.0, "textWords": 0, "input_text": "", "isHuman": 75},
            }

    inspector = ZeroGptInspector(client=StubClient())
    with pytest.raises(ZeroGptResponseError, match="EMPTY text"):
        inspector.inspect("The signal arrived on the four hundred and twelfth day.")


def test_client_requires_api_key():
    with pytest.raises(ValueError):
        ZeroGptClient(api_key="")


def test_4xx_raises_unavailable_without_retry():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    client = make_client(handler)
    with pytest.raises(ZeroGptUnavailableError, match="401"):
        client.detect("some text")
    assert len(calls) == 1  # auth/shape errors are not transient


def test_5xx_retries_then_succeeds():
    calls = []
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json=ok_body())

    client = make_client(handler, attempts=2)
    assert client.detect("some text") == ok_body()
    assert len(calls) == 2


def test_5xx_exhausts_attempts():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="broken")

    client = make_client(handler, attempts=2)
    with pytest.raises(ZeroGptUnavailableError, match="500"):
        client.detect("some text")


def test_transport_error_raises_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client = make_client(handler)
    with pytest.raises(ZeroGptUnavailableError, match="transport"):
        client.detect("some text")


def test_malformed_json_raises_response_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    client = make_client(handler)
    with pytest.raises(ZeroGptResponseError):
        client.detect("some text")


def test_non_object_body_raises_response_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3])

    client = make_client(handler)
    with pytest.raises(ZeroGptResponseError):
        client.detect("some text")


def test_inspector_maps_fake_percentage():
    class StubClient:
        def detect(self, text: str) -> dict:
            return ok_body()

    inspector = ZeroGptInspector(client=StubClient())
    assert inspector.inspect("Some AI-flavoured prose.") == pytest.approx(87.5)


def test_inspector_clamps_to_0_100():
    class StubClient:
        def __init__(self, fake: float) -> None:
            self.fake = fake

        def detect(self, text: str) -> dict:
            return {"data": {"fakePercentage": self.fake}}

    assert ZeroGptInspector(StubClient(142.0)).inspect("t") == pytest.approx(100.0)
    assert ZeroGptInspector(StubClient(-3.0)).inspect("t") == pytest.approx(0.0)


def test_inspector_long_text_raises_before_any_call():
    calls = []

    class StubClient:
        def detect(self, text: str) -> dict:
            calls.append(1)
            return ok_body()

    inspector = ZeroGptInspector(client=StubClient())
    with pytest.raises(ZeroGptTextTooLongError):
        inspector.inspect("x" * (MAX_TEXT_CHARS + 1))
    assert calls == []  # the 6k-char gate fires before the network


def test_inspector_missing_data_raises():
    class StubClient:
        def detect(self, text: str) -> dict:
            return {"error": "upstream"}

    inspector = ZeroGptInspector(client=StubClient())
    with pytest.raises(ZeroGptResponseError, match="data"):
        inspector.inspect("t")


def test_inspector_missing_fake_percentage_raises():
    class StubClient:
        def detect(self, text: str) -> dict:
            return {"data": {"isHuman": True}}

    inspector = ZeroGptInspector(client=StubClient())
    with pytest.raises(ZeroGptResponseError, match="fakePercentage"):
        inspector.inspect("t")


def test_inspector_wraps_arbitrary_client_errors():
    class StubClient:
        def detect(self, text: str) -> dict:
            raise RuntimeError("socket exploded")

    inspector = ZeroGptInspector(client=StubClient())
    with pytest.raises(ZeroGptUnavailableError, match="socket exploded"):
        inspector.inspect("t")
