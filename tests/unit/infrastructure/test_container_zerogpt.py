"""Container wiring tests for the opt-in ZeroGPT layer (all factories faked).

ZeroGPT must be OFF by default, fail loudly when enabled without a key,
register cleanly when enabled with a key, and be droppable from a fitted
feature_order without failing the build (same policy as the judge).
"""

import pytest

from ai_sniper.infrastructure import Container, Settings
from ai_sniper.infrastructure.ensemble_weights import EnsembleWeights, bootstrap_weights


class RecordingTokenizer:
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


def build_container(
    settings: Settings | None = None,
    client_factory=None,
    tokenizer_factory=None,
    desklib_model_factory=None,
    desklib_tokenizer_factory=None,
    judge_client_factory=None,
    zerogpt_client_factory=None,
    ensemble_loader=None,
) -> Container:
    """Full container with every remote/networking dependency faked offline."""
    settings = settings or Settings(layer1_provider="ollama", cloud_only=False, ollama_judge_secondary_model=None)
    return Container(
        settings,
        client_factory=client_factory or (lambda s: FakeOllamaClient(s.ollama_base_url, s.keep_alive, s.request_timeout_s)),
        tokenizer_factory=tokenizer_factory or (lambda s: RecordingTokenizer()),
        desklib_model_factory=desklib_model_factory or (lambda s, repo: object()),
        desklib_tokenizer_factory=desklib_tokenizer_factory or (lambda s: RecordingTokenizer()),
        judge_client_factory=judge_client_factory or (lambda s: object()),
        zerogpt_client_factory=zerogpt_client_factory or (lambda s: object()),
        ensemble_loader=ensemble_loader or (lambda s: bootstrap_weights()),
    )


def test_zerogpt_disabled_by_default():
    container = build_container(Settings(layer1_provider="ollama", cloud_only=False, ollama_judge_secondary_model=None))
    container.build()
    assert "zerogpt" not in container.registry.names()


def test_zerogpt_enabled_without_key_raises():
    container = build_container(Settings(layer1_provider="ollama", enable_zerogpt=True, zerogpt_api_key=None, cloud_only=False))
    with pytest.raises(ValueError, match="ZERO_GPT_API_KEY"):
        container.build()


def test_zerogpt_enabled_with_key_registers():
    settings = Settings(
        layer1_provider="ollama",
        enable_zerogpt=True,
        zerogpt_api_key="k-test",
        zerogpt_url="https://api.zerogpt.com",
        zerogpt_timeout_s=12.0,
        cloud_only=False,
        ollama_judge_secondary_model=None,
    )
    container = build_container(settings)
    container.build()
    assert "zerogpt" in container.registry.names()
    # the document-model method map degrades gracefully the same way the
    # judge does - zerogpt joins binoculars/stylometry/llm_judge there
    # (asserted indirectly: build() must not raise and layer_4 must exist)


def test_zerogpt_feature_in_weights_is_dropped_when_disabled():
    weights = EnsembleWeights(
        feature_order=["binoculars", "zerogpt"],
        bias=0.0,
        weights={"binoculars": 1.0, "zerogpt": 1.0},
    )
    container = build_container(
        Settings(layer1_provider="ollama", enable_zerogpt=False, cloud_only=False, ollama_judge_secondary_model=None),
        ensemble_loader=lambda s: weights,
    )
    container.build()  # must not fail the build on the unregistered feature
    assert "zerogpt" not in container.registry.names()
    assert "zerogpt" not in container.ensemble_features


def test_zerogpt_feature_in_weights_resolves_when_enabled():
    weights = EnsembleWeights(
        feature_order=["binoculars", "zerogpt"],
        bias=0.0,
        weights={"binoculars": 1.0, "zerogpt": 1.0},
    )
    container = build_container(
        Settings(layer1_provider="ollama", enable_zerogpt=True, zerogpt_api_key="k-test", cloud_only=False, ollama_judge_secondary_model=None),
        ensemble_loader=lambda s: weights,
    )
    container.build()
    assert container.ensemble_features == ["binoculars", "zerogpt"]
