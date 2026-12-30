"""Unit tests for the local Ollama qualitative rubric inspector (layer 3)."""

import json

import httpx
import pytest

from ai_sniper.infrastructure.layer3 import (
    LlmJudgeError,
    LlmJudgeInspector,
    LlmJudgeResponseError,
    LlmJudgeUnavailableError,
)


class FakeOllamaChat:
    """Records the chat_json payload and returns a scripted response."""

    def __init__(self, content: str, model: str) -> None:
        self.content = content
        self.model = model
        self.calls: list[dict] = []

    def chat_json(self, model: str, messages: list[dict], *, num_predict: int) -> dict:
        self.calls.append({"model": model, "messages": messages, "num_predict": num_predict})
        return {"message": {"content": self.content}}


class ExplodingChat:
    def chat_json(self, model: str, messages: list[dict], *, num_predict: int) -> dict:
        raise httpx.ConnectError("connection refused")


def make_judge(content: str, model: str = "qwen2.5:3b-instruct"):
    chat = FakeOllamaChat(content, model)
    judge = LlmJudgeInspector(client=chat, model=model)
    return judge, chat


def test_returns_the_parsed_float_score():
    judge, _chat = make_judge(json.dumps({"score": 4.5, "reason": "stock antithesis"}))
    assert judge.inspect("some narrative") == 4.5


def test_clamps_scores_into_the_1_to_5_band():
    judge, _chat = make_judge(json.dumps({"score": 9.2, "reason": "meh"}))
    assert judge.inspect("text") == 5.0
    judge, _chat = make_judge(json.dumps({"score": -2.0, "reason": "meh"}))
    assert judge.inspect("text") == 1.0


def test_integer_scores_are_accepted():
    judge, _chat = make_judge(json.dumps({"score": 3, "reason": "mid"}))
    assert judge.inspect("text") == 3.0


def test_missing_reason_is_tolerated():
    judge, _chat = make_judge(json.dumps({"score": 2.0}))
    assert judge.inspect("text") == 2.0


def test_strips_markdown_code_fences_around_json():
    judge, _chat = make_judge('```json\n{"score": 1.5, "reason": "organic"}\n```')
    assert judge.inspect("text") == 1.5


def test_sends_model_messages_and_token_cap():
    judge, chat = make_judge(json.dumps({"score": 2.0, "reason": "r"}))
    judge.inspect("the text under review")
    (call,) = chat.calls
    assert call["model"] == "qwen2.5:3b-instruct"
    assert call["num_predict"] == 1024
    roles = [message["role"] for message in call["messages"]]
    assert roles == ["system", "user"]
    user_text = call["messages"][1]["content"]
    assert "the text under review" in user_text
    assert "1.0" in user_text and "5.0" in user_text


def test_real_client_sends_json_format_and_zero_temperature():
    from ai_sniper.infrastructure.ollama.client import OllamaClient

    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"message": {"content": json.dumps({"score": 2.0, "reason": "r"})}})

    client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:11434")
    )
    judge = LlmJudgeInspector(client=client, model="qwen2.5:3b-instruct")
    assert judge.inspect("text") == 2.0
    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["format"] == "json"
    assert body["think"] is False
    assert body["options"]["temperature"] == 0.0
    assert body["options"]["num_predict"] == 1024
    assert body["stream"] is False
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_system_prompt_states_the_scale_and_json_contract():
    judge, chat = make_judge(json.dumps({"score": 2.0, "reason": "r"}))
    judge.inspect("t")
    system = chat.calls[0]["messages"][0]["content"].lower()
    assert "forensic" in system
    assert "json" in system
    assert "synthetic" in system


def test_malformed_payload_raises_response_error_not_transport_error():
    judge, _chat = make_judge("a sweeping melodramatic verdict, absolutely not json")
    with pytest.raises(LlmJudgeResponseError):
        judge.inspect("text")
    judge, _chat = make_judge(json.dumps({"reason": "no score here"}))
    with pytest.raises(LlmJudgeResponseError):
        judge.inspect("text")


def test_transport_failure_raises_unavailable_error():
    judge = LlmJudgeInspector(client=ExplodingChat(), model="qwen2.5:3b-instruct")
    with pytest.raises(LlmJudgeUnavailableError) as excinfo:
        judge.inspect("text")
    assert isinstance(excinfo.value, LlmJudgeError)


def test_is_a_detection_method():
    judge, _chat = make_judge(json.dumps({"score": 2.0, "reason": "r"}))
    from ai_sniper.domain.layer1 import DetectionMethod

    assert isinstance(judge, DetectionMethod)


def test_model_override_is_forwarded():
    judge, chat = make_judge(json.dumps({"score": 2.0, "reason": "r"}), model="llama3.2:3b")
    judge.inspect("t")
    assert chat.calls[0]["model"] == "llama3.2:3b"


def test_coerces_numeric_string_scores():
    judge, _chat = make_judge(json.dumps({"score": "3.8", "specificity": "4.2", "reason": "r"}))
    score, specificity, reason = judge.inspect_rich("t")
    assert reason == "r"
    assert score == 3.8
    assert specificity == 4.2


def test_voting_judge_drops_highest_and_lowest_and_tolerates_failures():
    from ai_sniper.infrastructure.layer3 import VotingJudgeInspector

    # 5 votes: drops lowest (2.5) and highest (4.5), averages middle 3 [3.1, 3.2, 3.3] -> 3.2
    five = [
        make_judge(json.dumps({"score": s, "specificity": 3.0}))[0]
        for s in (4.5, 3.1, 2.5, 3.3, 3.2)
    ]
    score, spec, _reasons = VotingJudgeInspector(five).inspect_rich("t")
    assert score == pytest.approx(3.2)
    assert spec == pytest.approx(3.0)

    # 5 votes with asymmetric tail: drops lowest (3.1) and highest (4.1), averages [3.2, 3.2, 3.9]
    skewed = [
        make_judge(json.dumps({"score": s, "specificity": 2.0}))[0]
        for s in (3.1, 3.2, 3.2, 3.9, 4.1)
    ]
    assert VotingJudgeInspector(skewed).inspect("t") == pytest.approx((3.2 + 3.2 + 3.9) / 3.0)

    # Fewer than 3 succeeding votes falls back cleanly to plain mean
    j1, _ = make_judge(json.dumps({"score": 2.7, "specificity": 3.0}))
    j3, _ = make_judge(json.dumps({"score": 3.8, "specificity": 4.0}))
    bad = LlmJudgeInspector(client=ExplodingChat(), model="inkling-2-small:cloud")
    resilient = VotingJudgeInspector([j1, bad, j3])
    assert resilient.inspect_rich("t")[:2] == (pytest.approx(3.25), pytest.approx(3.5))

    # All failing votes raise LlmJudgeUnavailableError
    all_bad = VotingJudgeInspector([bad, bad])
    with pytest.raises(LlmJudgeUnavailableError):
        all_bad.inspect_rich("t")

    with pytest.raises(ValueError):
        VotingJudgeInspector([])
