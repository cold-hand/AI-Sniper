"""Runtime settings, read from the environment."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Ollama's current logprobs surface accepts top_logprobs in [1, 20].
_TOP_LOGPROBS_CAP = 20
_PROVIDERS = ("huggingface", "ollama")


def _env_flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "true" if default else "false").strip().lower() in ("1", "true", "yes")


_LAYER1_PROVIDERS = ("huggingface", "ollama")
_WINDOW_CHOICE_PATH = "config/window_choice.json"


def _window_choice() -> dict:
    try:
        payload = json.loads(Path("config/window_choice.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) and "window_words" in payload else {}


def _resolve_window_sizes(env: dict) -> tuple[int, int]:
    """WINDOW_WORDS env wins; else the sweep choice; else the 120/60 defaults."""
    if env.get("WINDOW_WORDS"):
        words = max(1, int(env["WINDOW_WORDS"]))
    else:
        words = max(1, int(_window_choice().get("window_words", 120)))
    if env.get("WINDOW_STRIDE_WORDS"):
        stride = max(1, int(env["WINDOW_STRIDE_WORDS"]))
    else:
        stride = max(1, int(_window_choice().get("stride_words", round(words / 2))))
    return words, stride


@dataclass(frozen=True)
class Settings:
    """Deployment-tunable configuration.

    ``layer1_provider`` selects the scoring backend: "huggingface" (default)
    loads the true base/instruct weights via transformers for single-pass
    exact full-vocab scoring, "ollama" scores incrementally through a local
    Ollama server (top-20 logprobs, one HTTP request per token position).
    """

    ollama_base_url: str = "http://127.0.0.1:11434"
    observer_model: str = "qwen2.5:3b"
    performer_model: str = "qwen2.5:3b-instruct"
    top_logprobs: int = _TOP_LOGPROBS_CAP
    max_token_observed: int = 512
    hf_tokenizer_repo: str = "Qwen/Qwen2.5-3B"
    hf_cache_dir: str | None = None
    keep_alive: str = "30m"
    request_timeout_s: float = 300.0
    layer1_provider: str = "huggingface"
    hf_observer_model: str = "Qwen/Qwen2.5-3B"
    hf_performer_model: str = "Qwen/Qwen2.5-3B-Instruct"
    hf_top_k: int = 1000
    device: str | None = None
    load_in_4bit: bool = False
    desklib_model: str = "desklib/ai-text-detector-v1.01"
    desklib_max_tokens: int = 1024
    desklib_window_stride: int = 512
    ensemble_weights_path: str = "config/ensemble_weights.json"
    enable_llm_judge: bool = True
    ollama_judge_model: str = "glm-5.3-flash:cloud"
    ollama_judge_votes: int = 5
    ollama_judge_secondary_model: str | None = "inkling-2-small:cloud"
    ollama_judge_secondary_votes: int = 5
    cloud_only: bool = True
    enable_zerogpt: bool = False
    zerogpt_api_key: str | None = None
    zerogpt_url: str = "https://api.zerogpt.com"
    zerogpt_timeout_s: float = 30.0
    window_words: int = 120
    window_stride_words: int = 60
    share_review_threshold: float = 70.0
    segment_calibration_path: str = "config/segment_calibration.json"
    document_weights_path: str = "config/document_weights.json"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        max_token_observed = int(env.get("MAX_TOKEN_OBSERVED", "512"))
        if max_token_observed < 2:
            raise ValueError("MAX_TOKEN_OBSERVED must allow at least two tokens")
        layer1_provider = env.get("LAYER1_PROVIDER", "huggingface")
        if layer1_provider not in _PROVIDERS:
            raise ValueError(
                f"unknown LAYER1_PROVIDER: {layer1_provider!r} (expected one of {', '.join(_PROVIDERS)})"
            )
        window_words, window_stride = _resolve_window_sizes(env)
        return cls(
            ollama_base_url=env.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            observer_model=env.get("OBSERVER_MODEL", "qwen2.5:3b"),
            performer_model=env.get("PERFORMER_MODEL", "qwen2.5:3b-instruct"),
            top_logprobs=max(1, min(int(env.get("TOP_LOGPROBS", str(_TOP_LOGPROBS_CAP))), _TOP_LOGPROBS_CAP)),
            max_token_observed=max_token_observed,
            hf_tokenizer_repo=env.get("HF_TOKENIZER_REPO", "Qwen/Qwen2.5-3B"),
            hf_cache_dir=env.get("HF_CACHE_DIR"),
            keep_alive=env.get("KEEP_ALIVE", "30m"),
            request_timeout_s=float(env.get("REQUEST_TIMEOUT_S", "300")),
            layer1_provider=layer1_provider,
            hf_observer_model=env.get("HF_OBSERVER_MODEL", "Qwen/Qwen2.5-3B"),
            hf_performer_model=env.get("HF_PERFORMER_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
            hf_top_k=max(1, int(env.get("HF_TOP_K", "1000"))),
            device=env.get("DEVICE") or None,
            load_in_4bit=_env_flag("LOAD_IN_4BIT"),
            desklib_model=env.get("DESKLIB_MODEL", "desklib/ai-text-detector-v1.01"),
            desklib_max_tokens=max(1, int(env.get("DESKLIB_MAX_TOKENS", "1024"))),
            desklib_window_stride=max(1, int(env.get("DESKLIB_WINDOW_STRIDE", "512"))),
            ensemble_weights_path=env.get("ENSEMBLE_WEIGHTS_PATH", "config/ensemble_weights.json"),
            enable_llm_judge=_env_flag("ENABLE_LLM_JUDGE", default=True),
            ollama_judge_model=env.get("OLLAMA_JUDGE_MODEL", "glm-5.3-flash:cloud"),
            ollama_judge_votes=max(1, int(env.get("OLLAMA_JUDGE_VOTES", "5"))),
            ollama_judge_secondary_model=(
                env.get("OLLAMA_JUDGE_SECONDARY_MODEL", "inkling-2-small:cloud").strip() or None
            ),
            ollama_judge_secondary_votes=max(1, int(env.get("OLLAMA_JUDGE_SECONDARY_VOTES", "5"))),
            cloud_only=_env_flag("CLOUD_ONLY", default=True),
            enable_zerogpt=_env_flag("ZERO_GPT_ENABLED"),
            zerogpt_api_key=env.get("ZERO_GPT_API_KEY") or None,
            zerogpt_url=env.get("ZERO_GPT_URL", "https://api.zerogpt.com"),
            zerogpt_timeout_s=max(1.0, float(env.get("ZERO_GPT_TIMEOUT_S", "30"))),
            window_words=window_words,
            window_stride_words=window_stride,
            share_review_threshold=max(0.0, min(100.0, float(env.get("SHARE_REVIEW_THRESHOLD", "70.0")))),
            segment_calibration_path=env.get("SEGMENT_CALIBRATION_PATH", "config/segment_calibration.json"),
            document_weights_path=env.get("DOCUMENT_WEIGHTS_PATH", "config/document_weights.json"),
        )
