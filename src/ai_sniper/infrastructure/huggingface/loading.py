"""Singleton loading of HuggingFace causal LMs and tokenizers.

Weights are loaded once per (repo, device, quantization) and cached for the
process lifetime, so requests never reload weights.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_LOADER_LOCK = threading.Lock()
_CAUSAL_LM_CACHE: dict[tuple[str, str, bool, str | None], Any] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}

CausalLMLoader = Callable[[str, str, bool, str | None], Any]
TokenizerLoader = Callable[[str, str | None], Any]


def _dtype_key() -> str:
    """transformers 5+ renamed torch_dtype to dtype."""
    major = int(transformers.__version__.split(".")[0])
    return "dtype" if major >= 5 else "torch_dtype"


def resolve_device(explicit: str | None) -> str:
    """Chosen device: the explicit setting, else cuda when available."""
    if explicit:
        return explicit
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_causal_lm_default(repo_id: str, device: str, load_in_4bit: bool, cache_dir: str | None):
    kwargs: dict[str, Any] = {_dtype_key(): torch.bfloat16}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        kwargs["device_map"] = "auto"
    elif device == "cuda":
        # auto lets accelerate offload layers when 2x bf16 models exceed VRAM
        kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = {"": "cpu"}
    return AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)


def _load_tokenizer_default(repo_id: str, cache_dir: str | None):
    if cache_dir:
        return AutoTokenizer.from_pretrained(repo_id, cache_dir=cache_dir)
    return AutoTokenizer.from_pretrained(repo_id)


def load_causal_lm(
    repo_id: str,
    *,
    device: str,
    load_in_4bit: bool,
    cache_dir: str | None = None,
    loader: CausalLMLoader | None = None,
):
    """Return the cached causal LM, loading it once per key."""
    key = (repo_id, device, bool(load_in_4bit), cache_dir)
    with _LOADER_LOCK:
        if key not in _CAUSAL_LM_CACHE:
            effective: CausalLMLoader = loader or _load_causal_lm_default
            _CAUSAL_LM_CACHE[key] = effective(repo_id, device, bool(load_in_4bit), cache_dir)
        return _CAUSAL_LM_CACHE[key]


def load_hf_tokenizer(repo_id: str, *, cache_dir: str | None = None, loader: TokenizerLoader | None = None):
    """Return the cached tokenizer, loading it once per repo."""
    with _LOADER_LOCK:
        if repo_id not in _TOKENIZER_CACHE:
            effective: TokenizerLoader = loader or _load_tokenizer_default
            _TOKENIZER_CACHE[repo_id] = effective(repo_id, cache_dir)
        return _TOKENIZER_CACHE[repo_id]


def clear_loaded_models() -> None:
    """Test hook: forget every cached model/tokenizer."""
    with _LOADER_LOCK:
        _CAUSAL_LM_CACHE.clear()
        _TOKENIZER_CACHE.clear()
