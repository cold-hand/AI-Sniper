import pytest
import torch

from ai_sniper.infrastructure import Container, SerializedInspectUseCase, Settings
from ai_sniper.infrastructure.ensemble_weights import EnsembleWeights, bootstrap_weights
from ai_sniper.application.text_normalization import AsciiNormalizedMethod
from ai_sniper.domain.layer3 import StylometryMethod
from ai_sniper.infrastructure.layer3 import LlmJudgeInspector
from ai_sniper.infrastructure.layer2 import DesklibDetectionMethod


class FakeOllamaClient:
    def __init__(self, base_url: str, keep_alive: str, timeout_s: float) -> None:
        self.base_url = base_url

    # unused protocol methods

    def generate_raw(self, *args, **kwargs):  # pragma: no cover
        raise AssertionError("desklib tests never touch ollama")


class RecordingTokenizer:
    def encode(self, text: str) -> list[int]:
        return []

    def decode_prefix(self, token_ids: list[int], upto: int) -> str:
        return ""

    def id_for_bytes(self, raw: bytes) -> int | None:
        return None


class FakeDesklibTokenizer:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.seen.append(text)
        return [1, 2, 3]


class FakeDesklibModule:
    """Stands in for the torch module inside DesklibTorchModel."""

    def __call__(self, input_ids, attention_mask):
        return torch.tensor([[0.25]])


def fake_desklib_model_factory(_settings: Settings, _repo: str):
    return FakeDesklibModule()


def fake_desklib_tokenizer_factory(_settings: Settings):
    return FakeDesklibTokenizer()


def make_layer2_container(
    settings: Settings | None = None,
    weights: EnsembleWeights | None = None,
    *,
    hf_model_factory=None,
    hf_tokenizer_factory=None,
    judge_client_factory=None,
    **kwargs,
):
    weights = weights or bootstrap_weights()
    loader_calls: list[Settings] = []

    def ensemble_loader(s: Settings):
        loader_calls.append(s)
        return weights

    container = Container(
        settings or Settings(layer1_provider="ollama", cloud_only=False, ollama_judge_secondary_model=None),
        client_factory=lambda s: FakeOllamaClient(s.ollama_base_url, s.keep_alive, s.request_timeout_s),
        tokenizer_factory=lambda s: RecordingTokenizer(),
        hf_model_factory=hf_model_factory or (lambda s, repo: object()),
        hf_tokenizer_factory=hf_tokenizer_factory or (lambda s: object()),
        desklib_model_factory=fake_desklib_model_factory,
        desklib_tokenizer_factory=fake_desklib_tokenizer_factory,
        judge_client_factory=judge_client_factory or (lambda s: object()),
        ensemble_loader=ensemble_loader,
        **kwargs,
    )
    return container, weights, loader_calls


def test_build_registers_desklib_in_the_registry():
    container, _weights, _calls = make_layer2_container()
    container.build()
    assert container.registry.names() == ["perplexity", "cross_perplexity", "binoculars", "desklib", "stylometry", "llm_judge"]
    assert container.registry.default_name() == "binoculars"
    desklib = container.registry.get("desklib")
    assert isinstance(desklib, AsciiNormalizedMethod)
    assert isinstance(desklib._inner, DesklibDetectionMethod)


def test_desklib_method_is_wired_with_settings():
    settings = Settings(
        layer1_provider="ollama",
        desklib_max_tokens=77,
        desklib_window_stride=11,
        cloud_only=False,
        ollama_judge_secondary_model=None,
    )
    container, _weights, _calls = make_layer2_container(settings)
    container.build()
    desklib = container.registry.get("desklib")
    assert desklib._inner._window_tokens == 77
    assert desklib._inner._window_stride == 11
    assert desklib._inner._tokenizer is not None


def test_desklib_scores_normalized_text_only():
    container, _weights, _calls = make_layer2_container()
    container.build()
    desklib = container.registry.get("desklib")
    desklib.inspect("didn’t crack — whisper “raw”")
    fake_tokenizer = desklib._inner._tokenizer
    assert fake_tokenizer.seen == ["didn't crack -- whisper \"raw\""]


def test_desklib_methods_are_independent_of_layer1_provider():
    container, _weights, _calls = make_layer2_container(
        Settings(layer1_provider="huggingface", cloud_only=False, ollama_judge_secondary_model=None)
    )
    container.build()
    assert container.registry.get("desklib") is not None


def test_ensemble_use_case_wraps_registry_methods_and_scorer():
    container, weights, loader_calls = make_layer2_container()
    container.build()
    assert isinstance(container.ensemble_use_case, SerializedInspectUseCase)
    inner = container.ensemble_use_case._use_case
    assert {name: inner._methods[name] for name in weights.feature_order} == {
        name: container.registry.get(name) for name in weights.feature_order
    }
    assert inner._scorer.evaluate({"desklib": 4.25, "binoculars": 1.14}).ai_likelihood > 50.0
    assert len(loader_calls) == 1


def test_layer1_and_layer2_share_one_scoring_lock():
    container, _weights, _calls = make_layer2_container()
    container.build()
    assert container.use_case._lock is container.ensemble_use_case._lock


def test_missing_feature_method_fails_the_build():
    weights = EnsembleWeights(feature_order=["desklib", "ghost"], bias=1.0, weights={"desklib": 1.0, "ghost": 1.0})
    container, _weights, _calls = make_layer2_container(weights=weights)
    with pytest.raises(ValueError, match="ghost"):
        container.build()


def test_desklib_factories_receive_settings_and_repo():
    seen: list[tuple[Settings, str]] = []

    def model_factory(s: Settings, repo: str):
        seen.append((s, repo))
        return FakeDesklibModule()

    container = Container(
        Settings(layer1_provider="ollama", desklib_model="desklib/x", cloud_only=False, ollama_judge_secondary_model=None),
        client_factory=lambda s: FakeOllamaClient(s.ollama_base_url, s.keep_alive, s.request_timeout_s),
        tokenizer_factory=lambda s: RecordingTokenizer(),
        desklib_model_factory=model_factory,
        desklib_tokenizer_factory=fake_desklib_tokenizer_factory,
        judge_client_factory=lambda s: object(),
        ensemble_loader=lambda _s: bootstrap_weights(),
    )
    container.build()
    assert seen == [(container.settings, "desklib/x")]


def test_layer3_inspectors_are_registered_and_receive_raw_text():
    class ScriptedJudgeChat:
        def __init__(self) -> None:
            import json

            self.payload = json.dumps({"score": 2.0, "reason": "organic"})

        def chat_json(self, model: str, messages: list[dict], *, num_predict: int) -> dict:
            self.model = model
            self.messages = messages
            return {"message": {"content": self.payload}}

    chat = ScriptedJudgeChat()
    container, _weights, _calls = make_layer2_container(
        Settings(layer1_provider="ollama", cloud_only=False, ollama_judge_votes=1, ollama_judge_secondary_model=None),
        judge_client_factory=lambda s: chat,
    )
    container.build()
    stylometry = container.registry.get("stylometry")
    judge = container.registry.get("llm_judge")
    from ai_sniper.domain.layer1 import DetectionMethod

    assert isinstance(stylometry, StylometryMethod)
    assert isinstance(judge, LlmJudgeInspector)
    assert isinstance(stylometry, DetectionMethod) and isinstance(judge, DetectionMethod)
    # Layer 3 receives the RAW string: typographic em-dashes survive into the scorer.
    raw_text = "dashes — stay raw; semicolons count"
    stylometry_score = stylometry.inspect(raw_text)
    judge_score = judge.inspect(raw_text)
    assert stylometry_score > 0.0
    assert judge_score == 2.0


def test_llm_judge_is_disabled_by_env_toggle():
    container, _weights, _calls = make_layer2_container(
        Settings(layer1_provider="ollama", enable_llm_judge=False, cloud_only=False)
    )
    container.build()
    assert "llm_judge" not in container.registry.names()
    assert "stylometry" in container.registry.names()


def test_disabled_judge_is_dropped_from_the_ensemble_features():
    weights = EnsembleWeights(
        feature_order=["desklib", "stylometry", "llm_judge"],
        bias=1.0,
        weights={"desklib": 1.0, "stylometry": 0.5, "llm_judge": 1.0},
    )
    container, _w, _calls = make_layer2_container(
        Settings(layer1_provider="ollama", enable_llm_judge=False, cloud_only=False),
        weights=weights,
    )
    container.build()
    assert container.ensemble_features == ["desklib", "stylometry"]
    inner = container.ensemble_use_case._use_case
    assert set(inner._methods) == {"desklib", "stylometry"}


def test_settings_desklib_and_ensemble_defaults():
    settings = Settings.from_env()
    assert settings.desklib_model == "desklib/ai-text-detector-v1.01"
    assert settings.desklib_max_tokens == 1024
    assert settings.desklib_window_stride == 512
    assert settings.ensemble_weights_path == "config/ensemble_weights.json"


def test_settings_read_desklib_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DESKLIB_MODEL", "desklib/custom")
    monkeypatch.setenv("DESKLIB_MAX_TOKENS", "256")
    monkeypatch.setenv("DESKLIB_WINDOW_STRIDE", "64")
    monkeypatch.setenv("ENSEMBLE_WEIGHTS_PATH", "/tmp/weights.json")
    settings = Settings.from_env()
    assert settings.desklib_model == "desklib/custom"
    assert settings.desklib_max_tokens == 256
    assert settings.desklib_window_stride == 64
    assert settings.ensemble_weights_path == "/tmp/weights.json"
