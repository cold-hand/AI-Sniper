"""Unit tests for HF model/tokenizer singleton loading helpers."""

import pytest

from ai_sniper.infrastructure.huggingface import clear_loaded_models, load_causal_lm, load_hf_tokenizer


def test_causal_lm_is_cached_per_repo_and_settings():
    calls: list[tuple[str, str, bool, str | None]] = []

    def loader(repo_id: str, device: str, load_in_4bit: bool, cache_dir: str | None):
        calls.append((repo_id, device, load_in_4bit, cache_dir))
        return object()

    first = load_causal_lm("m/a", device="cpu", load_in_4bit=False, loader=loader)
    second = load_causal_lm("m/a", device="cpu", load_in_4bit=False, loader=loader)
    other = load_causal_lm("m/b", device="cpu", load_in_4bit=False, loader=loader)
    quantized = load_causal_lm("m/a", device="cpu", load_in_4bit=True, loader=loader)
    relocated = load_causal_lm("m/a", device="cpu", load_in_4bit=False, cache_dir="D:/hf", loader=loader)

    assert first is second
    assert other is not first
    assert quantized is not first
    assert relocated is not first
    assert calls == [
        ("m/a", "cpu", False, None),
        ("m/b", "cpu", False, None),
        ("m/a", "cpu", True, None),
        ("m/a", "cpu", False, "D:/hf"),
    ]

    clear_loaded_models()
    again = load_causal_lm("m/a", device="cpu", load_in_4bit=False, loader=loader)
    assert again is not first
    assert len(calls) == 5


def test_tokenizer_is_cached_per_repo():
    calls: list[tuple[str, str | None]] = []

    def loader(repo_id: str, cache_dir: str | None):
        calls.append((repo_id, cache_dir))
        return object()

    first = load_hf_tokenizer("t/a", loader=loader)
    second = load_hf_tokenizer("t/a", loader=loader)
    other = load_hf_tokenizer("t/b", cache_dir="D:/hf", loader=loader)
    assert first is second
    assert other is not first
    assert calls == [("t/a", None), ("t/b", "D:/hf")]


def test_resolve_device_prefers_explicit_then_cuda(monkeypatch: pytest.MonkeyPatch):
    from ai_sniper.infrastructure.huggingface import resolve_device

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert resolve_device(None) == "cuda"
    assert resolve_device("cpu") == "cpu"

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert resolve_device(None) == "cpu"


def test_default_loader_receives_bfloat16_and_device(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def fake_from_pretrained(repo_id: str, **kwargs):
        captured.update(kwargs)
        return object()

    import ai_sniper.infrastructure.huggingface.loading as loading

    monkeypatch.setattr(loading.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(loading, "AutoModelForCausalLM", type("M", (), {"from_pretrained": staticmethod(fake_from_pretrained)}))

    model = loading._load_causal_lm_default("Qwen/Qwen2.5-3B", device="cuda", load_in_4bit=False, cache_dir=None)
    assert model is not None
    assert captured[loading._dtype_key()] is loading.torch.bfloat16
    assert "cache_dir" not in captured
    assert captured["device_map"] == "auto"
    assert "quantization_config" not in captured


def test_default_loader_forwards_cache_dir(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def fake_from_pretrained(repo_id: str, **kwargs):
        captured.update(kwargs)
        return object()

    import ai_sniper.infrastructure.huggingface.loading as loading

    monkeypatch.setattr(loading, "AutoModelForCausalLM", type("M", (), {"from_pretrained": staticmethod(fake_from_pretrained)}))

    loading._load_causal_lm_default("Qwen/Qwen2.5-3B", device="cuda", load_in_4bit=False, cache_dir="D:/hf-cache")
    assert captured["cache_dir"] == "D:/hf-cache"


def test_default_loader_builds_4bit_quantization_when_enabled(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def fake_from_pretrained(repo_id: str, **kwargs):
        captured.update(kwargs)
        return object()

    import ai_sniper.infrastructure.huggingface.loading as loading

    monkeypatch.setattr(loading, "AutoModelForCausalLM", type("M", (), {"from_pretrained": staticmethod(fake_from_pretrained)}))

    model = loading._load_causal_lm_default("Qwen/Qwen2.5-3B", device="cuda", load_in_4bit=True, cache_dir=None)
    assert model is not None
    assert captured["device_map"] == "auto"
    assert captured["quantization_config"].load_in_4bit is True
