"""Unit tests for the composition root wiring (DI container)."""

import pytest

from ai_sniper.application import InspectTextUseCase, MethodRegistry
from ai_sniper.infrastructure import (
    Container,
    SerializedInspectUseCase,
    Settings,
)
from ai_sniper.infrastructure.ensemble_weights import bootstrap_weights
from ai_sniper.infrastructure.huggingface import HuggingFaceLanguageModel
from ai_sniper.infrastructure.ollama import OllamaClient, OllamaLanguageModel


class RecordingTokenizer:
    calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        return []

    def decode_prefix(self, token_ids: list[int], upto: int) -> str:
        return ""

    def id_for_bytes(self, raw: bytes) -> int | None:
        return None


class FakeOllamaClient:
    def __init__(self, base_url: str, keep_alive: str, timeout_s: float) -> None:
        self.base_url = base_url
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or Settings(layer1_provider="ollama", cloud_only=False, ollama_judge_secondary_model=None)
    return Container(
        settings,
        client_factory=lambda s: FakeOllamaClient(s.ollama_base_url, s.keep_alive, s.request_timeout_s),
        tokenizer_factory=lambda s: RecordingTokenizer(),
        desklib_model_factory=lambda s, repo: object(),
        desklib_tokenizer_factory=lambda s: RecordingTokenizer(),
        judge_client_factory=lambda s: object(),
        ensemble_loader=lambda s: bootstrap_weights(),
    )


def test_container_wires_use_case_and_registry():
    container = build_container()
    container.build()
    assert isinstance(container.use_case, SerializedInspectUseCase)
    registry: MethodRegistry = container.registry
    assert registry.names() == ["perplexity", "cross_perplexity", "binoculars", "desklib", "stylometry", "llm_judge"]
    assert registry.default_name() == "binoculars"


def test_container_binds_observer_and_performer_adapters():
    container = build_container()
    container.build()
    assert isinstance(container.observer, OllamaLanguageModel)
    assert isinstance(container.performer, OllamaLanguageModel)
    assert container.observer is not container.performer
    assert container.observer._model_name == "qwen2.5:3b"
    assert container.performer._model_name == "qwen2.5:3b-instruct"


def test_container_shares_single_client_between_adapters():
    container = build_container()
    container.build()
    assert isinstance(container.client, FakeOllamaClient)
    assert container.observer._client is container.client
    assert container.performer._client is container.client
    assert container.tokenizer is not None


def test_container_passes_settings_into_client():
    settings = Settings(
        layer1_provider="ollama",
        ollama_base_url="http://x:1",
        keep_alive="1m",
        request_timeout_s=42.0,
        cloud_only=False,
        ollama_judge_secondary_model=None,
    )
    container = build_container(settings)
    container.build()
    client = container.client
    assert client.base_url == "http://x:1"
    assert client.keep_alive == "1m"
    assert client.timeout_s == 42.0


def test_use_case_reports_accessors_before_build():
    container = build_container()
    try:
        container.use_case
    except RuntimeError as exc:
        assert "build" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError before build()")


# ---------------------------------------------------------------------------
# HuggingFace provider switching
# ---------------------------------------------------------------------------


def make_hf_container(settings: Settings | None = None):
    """Container wired with fake HF model/tokenizer factories."""
    repos: list[str] = []
    models: dict[str, object] = {}
    fake_tokenizer = object()

    def fake_model_factory(_settings: Settings, repo_id: str):
        repos.append(repo_id)
        if repo_id not in models:
            models[repo_id] = object()
        return models[repo_id]

    container = Container(
        settings or Settings(cloud_only=False, ollama_judge_secondary_model=None),
        hf_model_factory=fake_model_factory,
        hf_tokenizer_factory=lambda _settings: fake_tokenizer,
        desklib_model_factory=lambda _settings, _repo: object(),
        desklib_tokenizer_factory=lambda _settings: RecordingTokenizer(),
        judge_client_factory=lambda _settings: object(),
        ensemble_loader=lambda _settings: bootstrap_weights(),
    )
    return container, repos, models, fake_tokenizer


def test_build_wires_huggingface_provider_by_default():
    container, repos, models, fake_tokenizer = make_hf_container()
    container.build()
    assert repos == ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"]
    assert isinstance(container.observer, HuggingFaceLanguageModel)
    assert isinstance(container.performer, HuggingFaceLanguageModel)
    assert container.observer is not container.performer
    assert container.observer._model is models["Qwen/Qwen2.5-3B"]
    assert container.performer._model is models["Qwen/Qwen2.5-3B-Instruct"]
    assert container.observer._tokenizer is fake_tokenizer
    assert container.performer._tokenizer is fake_tokenizer
    assert isinstance(container.use_case, SerializedInspectUseCase)
    assert container.registry.names() == ["perplexity", "cross_perplexity", "binoculars", "desklib", "stylometry", "llm_judge"]


def test_hf_provider_honours_top_k_and_truncation_settings():
    settings = Settings(hf_top_k=7, max_token_observed=33, cloud_only=False, ollama_judge_secondary_model=None)
    container, _repos, _models, _tokenizer = make_hf_container(settings)
    container.build()
    assert container.observer._top_k == 7
    assert container.observer._max_token_observed == 33
    assert container.performer._top_k == 7


def test_build_rejects_unknown_provider():
    container, *_ = make_hf_container(Settings(layer1_provider="llamacpp", cloud_only=False))
    with pytest.raises(ValueError):
        container.build()


def test_hf_factories_receive_settings():
    seen: list[Settings] = []

    def factory(_settings: Settings, _repo: str):
        seen.append(_settings)
        return object()

    settings = Settings(cloud_only=False, ollama_judge_secondary_model=None)
    container, *_ = make_hf_container(settings)
    container._hf_model_factory = factory  # type: ignore[assignment]
    container.build()
    assert seen == [settings, settings]
