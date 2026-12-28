"""Unit tests for cloud-only Dual Judge container bootstrap (Option A)."""

import json

import pytest

from ai_sniper.infrastructure import Container, Settings
from ai_sniper.infrastructure.layer3 import LlmJudgeInspector, VotingJudgeInspector


class ScriptedJudgeClient:
    def __init__(self, scores_by_model: dict[str, tuple[float, float]]) -> None:
        self._scores = scores_by_model
        self.models_called: list[str] = []

    def chat_json(self, model: str, messages: list[dict], *, num_predict: int) -> dict:
        self.models_called.append(model)
        score, spec = self._scores[model]
        return {"message": {"content": json.dumps({"score": score, "specificity": spec})}}


def _boom(*_args, **_kwargs):
    raise AssertionError("cloud_only=True must never load local HF or Desklib models")


def test_cloud_only_container_skips_local_models_and_wires_dual_judges():
    clients: list[ScriptedJudgeClient] = []

    def judge_client_factory(_settings: Settings):
        client = ScriptedJudgeClient(
            {
                "glm-5.3-flash:cloud": (4.2, 2.0),
                "inkling-2-small:cloud": (4.5, 1.8),
            }
        )
        clients.append(client)
        return client

    settings = Settings(cloud_only=True)
    container = Container(
        settings,
        client_factory=_boom,
        tokenizer_factory=_boom,
        hf_model_factory=_boom,
        hf_tokenizer_factory=_boom,
        desklib_model_factory=_boom,
        desklib_tokenizer_factory=_boom,
        judge_client_factory=judge_client_factory,
    )
    container.build()

    assert container.registry.names() == ["stylometry", "llm_judge", "llm_judge_secondary"]
    assert container.registry.default_name() == "llm_judge"
    assert isinstance(container.registry.get("llm_judge"), LlmJudgeInspector)
    assert isinstance(container.registry.get("llm_judge_secondary"), VotingJudgeInspector)
    # 1 primary judge client + 5 parallel secondary vote clients, all distinct
    assert len(clients) == 6
    assert len({id(c) for c in clients}) == 6

    result = container.document_use_case.execute("This is a sample Reddit post for moderator review.")
    assert result.layer_scores["llm_judge"] == pytest.approx(4.2)
    assert result.layer_scores["llm_judge_secondary"] == pytest.approx(4.5)
    assert result.window_config == {"mode": "cloud_only"}
    assert result.ai_likelihood > 65.0
    assert result.flag_for_review is True
