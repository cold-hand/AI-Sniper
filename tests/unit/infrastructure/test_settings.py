"""Unit tests for runtime settings."""

import pytest

from ai_sniper.infrastructure import Settings


def test_defaults_target_local_ollama_and_paper_models():
    settings = Settings()
    assert settings.layer1_provider == "huggingface"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.observer_model == "qwen2.5:3b"
    assert settings.performer_model == "qwen2.5:3b-instruct"
    assert settings.top_logprobs == 20
    assert settings.max_token_observed == 512
    assert settings.hf_tokenizer_repo == "Qwen/Qwen2.5-3B"
    assert settings.hf_observer_model == "Qwen/Qwen2.5-3B"
    assert settings.hf_performer_model == "Qwen/Qwen2.5-3B-Instruct"
    assert settings.hf_top_k == 1000
    assert settings.device is None
    assert settings.load_in_4bit is False


def test_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434")
    monkeypatch.setenv("OBSERVER_MODEL", "llama3.2:3b")
    monkeypatch.setenv("MAX_TOKEN_OBSERVED", "128")
    monkeypatch.setenv("HF_TOKENIZER_REPO", "Qwen/Qwen2.5-1.5B")
    settings = Settings.from_env()
    assert settings.ollama_base_url == "http://10.0.0.5:11434"
    assert settings.observer_model == "llama3.2:3b"
    assert settings.max_token_observed == 128
    assert settings.hf_tokenizer_repo == "Qwen/Qwen2.5-1.5B"


def test_provider_and_hf_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LAYER1_PROVIDER", "ollama")
    monkeypatch.setenv("HF_OBSERVER_MODEL", "Qwen/Qwen2.5-1.5B")
    monkeypatch.setenv("HF_PERFORMER_MODEL", "Qwen/Qwen2.5-14B-Instruct")
    monkeypatch.setenv("HF_TOP_K", "50")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("LOAD_IN_4BIT", "true")
    settings = Settings.from_env()
    assert settings.layer1_provider == "ollama"
    assert settings.hf_observer_model == "Qwen/Qwen2.5-1.5B"
    assert settings.hf_performer_model == "Qwen/Qwen2.5-14B-Instruct"
    assert settings.hf_top_k == 50
    assert settings.device == "cpu"
    assert settings.load_in_4bit is True


def test_load_in_4bit_accepts_false_variants(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOAD_IN_4BIT", "false")
    assert Settings.from_env().load_in_4bit is False
    monkeypatch.setenv("LOAD_IN_4BIT", "1")
    assert Settings.from_env().load_in_4bit is True
    monkeypatch.setenv("LOAD_IN_4BIT", "0")
    assert Settings.from_env().load_in_4bit is False


def test_llm_judge_defaults_enable_cloud_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENABLE_LLM_JUDGE", raising=False)
    monkeypatch.delenv("OLLAMA_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_JUDGE_VOTES", raising=False)
    monkeypatch.delenv("OLLAMA_JUDGE_SECONDARY_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_JUDGE_SECONDARY_VOTES", raising=False)
    monkeypatch.delenv("CLOUD_ONLY", raising=False)
    settings = Settings.from_env()
    assert settings.enable_llm_judge is True
    assert settings.ollama_judge_model == "glm-5.3-flash:cloud"
    assert settings.ollama_judge_votes == 5
    assert settings.ollama_judge_secondary_model == "inkling-2-small:cloud"
    assert settings.ollama_judge_secondary_votes == 5
    assert settings.cloud_only is True


def test_cloud_only_and_secondary_judge_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CLOUD_ONLY", "false")
    monkeypatch.setenv("OLLAMA_JUDGE_VOTES", "1")
    monkeypatch.setenv("OLLAMA_JUDGE_SECONDARY_MODEL", "")
    monkeypatch.setenv("OLLAMA_JUDGE_SECONDARY_VOTES", "3")
    settings = Settings.from_env()
    assert settings.cloud_only is False
    assert settings.ollama_judge_votes == 1
    assert settings.ollama_judge_secondary_model is None
    assert settings.ollama_judge_secondary_votes == 3
    monkeypatch.setenv("OLLAMA_JUDGE_SECONDARY_MODEL", "custom:cloud")
    assert Settings.from_env().ollama_judge_secondary_model == "custom:cloud"


def test_llm_judge_toggle_and_model_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENABLE_LLM_JUDGE", "false")
    monkeypatch.setenv("OLLAMA_JUDGE_MODEL", "llama3.2:3b")
    settings = Settings.from_env()
    assert settings.enable_llm_judge is False
    assert settings.ollama_judge_model == "llama3.2:3b"
    monkeypatch.setenv("ENABLE_LLM_JUDGE", "1")
    assert Settings.from_env().enable_llm_judge is True


def test_unknown_provider_is_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LAYER1_PROVIDER", "llamacpp")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_top_logprobs_is_clamped_to_provider_cap(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TOP_LOGPROBS", "999")
    assert Settings.from_env().top_logprobs == 20
    monkeypatch.setenv("TOP_LOGPROBS", "0")
    assert Settings.from_env().top_logprobs == 1


def test_max_token_observed_must_allow_two_positions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAX_TOKEN_OBSERVED", "1")
    with pytest.raises(ValueError):
        Settings.from_env()
