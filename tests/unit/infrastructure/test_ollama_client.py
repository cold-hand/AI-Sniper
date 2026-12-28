"""Contract tests for the Ollama HTTP client (infrastructure)."""

import json

import httpx
import pytest

from ai_sniper.infrastructure.ollama import OllamaClient, OllamaError

BASE = "http://ollama.test:11434"


class RecordingTransport(httpx.BaseTransport):
    """Serves queued responses and records request payloads."""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.requests: list[dict] = []

    def handle_request(self, request):
        self.requests.append(json.loads(request.read()))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        content = json.dumps(body).encode()
        return httpx.Response(status, content=content, headers={"content-type": "application/json"})


def make_client(responses: list):
    transport = RecordingTransport(responses)
    http_client = httpx.Client(transport=transport, base_url=BASE)
    return OllamaClient(http_client=http_client, keep_alive="30m"), transport


def test_generate_raw_sends_pinned_scoring_payload():
    ok = (200, {"logprobs": [{"token": "x", "logprob": -1.0, "bytes": [120], "top_logprobs": []}], "done": True})
    client, transport = make_client([ok])

    client.generate_raw("qwen2.5:3b", prompt="AAA", top_logprobs=20)

    (payload,) = transport.requests
    assert payload["model"] == "qwen2.5:3b"
    assert payload["prompt"] == "AAA"
    assert payload["stream"] is False
    assert payload["raw"] is True
    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == 20
    assert payload["keep_alive"] == "30m"
    assert payload["options"] == {
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0,
        "repeat_penalty": 1.0,
        "num_predict": 1,
    }


def test_generate_raw_returns_parsed_body():
    ok = (200, {"logprobs": [{"token": "x", "logprob": -1.0, "bytes": [120], "top_logprobs": []}], "done": True})
    client, _ = make_client([ok])
    body = client.generate_raw("m", prompt="p", top_logprobs=20)
    assert body["done"] is True


def test_server_error_is_retried_then_succeeds():
    client, transport = make_client([(500, {"error": "boom"}), (200, {"logprobs": [], "done": True})])
    body = client.generate_raw("m", prompt="p", top_logprobs=20)
    assert body["done"] is True
    assert len(transport.requests) == 2


def test_persistent_server_error_raises_ollama_error():
    client, transport = make_client([(500, {"error": "boom"})] * 3)
    with pytest.raises(OllamaError):
        client.generate_raw("m", prompt="p", top_logprobs=20)
    assert len(transport.requests) == 3


def test_transport_failure_is_retried():
    client, _ = make_client([httpx.ConnectError("down"), (200, {"logprobs": [], "done": True})])
    body = client.generate_raw("m", prompt="p", top_logprobs=20)
    assert body["done"] is True


def test_error_field_in_response_raises():
    client, _ = make_client([(200, {"error": "model not found"})])
    with pytest.raises(OllamaError, match="model not found"):
        client.generate_raw("m", prompt="p", top_logprobs=20)


def test_chat_json_sends_deterministic_options():
    ok = (200, {"message": {"content": '{"score": 2.5}'}, "done": True})
    client, transport = make_client([ok])
    client.chat_json("inkling-2-small:cloud", [{"role": "user", "content": "hi"}], num_predict=512)
    (payload,) = transport.requests
    assert payload["format"] == "json"
    assert payload["think"] is False
    assert payload["options"] == {
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "num_predict": 512,
    }
