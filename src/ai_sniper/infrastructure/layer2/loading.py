"""Singleton loading for the desklib detector (module, tokenizer, snapshot)."""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, DebertaV2Config

from .desklib import DesklibAIDetectionModel

_DETECTOR_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}

ModelLoader = Callable[[str, str], Any]
TokenizerLoader = Callable[[str], Any]


def _snapshot_dir(repo_id: str, cache_dir: str | None) -> str:
    kwargs: dict[str, Any] = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    return snapshot_download(repo_id, **kwargs)


def _load_desklib_default(repo_id: str, device: str, cache_dir: str | None = None):
    local_dir = _snapshot_dir(repo_id, cache_dir)
    config = DebertaV2Config.from_pretrained(local_dir)
    module = DesklibAIDetectionModel(config)
    weights_path = os.path.join(local_dir, "model.safetensors")
    state = load_file(weights_path)
    # strict=True guarantees the architecture matches the checkpoint exactly.
    module.load_state_dict(state, strict=True)
    module.eval()
    return module.to(device)


def _load_tokenizer_default(repo_id: str, cache_dir: str | None = None):
    local_dir = _snapshot_dir(repo_id, cache_dir)
    return AutoTokenizer.from_pretrained(local_dir)


def load_desklib_model(
    repo_id: str,
    *,
    device: str,
    cache_dir: str | None = None,
    loader: Callable[[str, str], Any] | None = None,
):
    """Cached causal LM for layer 2, keyed on (repo_id, device)."""
    key = (repo_id, str(device))
    with _DETECTOR_LOCK:
        if key not in _MODEL_CACHE:
            effective: ModelLoader = loader or _load_desklib_default
            _MODEL_CACHE[key] = effective(repo_id, str(device))
        return _MODEL_CACHE[key]


def load_desklib_tokenizer(repo_id: str, *, cache_dir: str | None = None, loader: Callable[[str], Any] | None = None):
    """Cached tokenizer for layer 2, keyed on repo_id."""
    with _DETECTOR_LOCK:
        if repo_id not in _TOKENIZER_CACHE:
            effective: TokenizerLoader = loader or _load_tokenizer_default
            _TOKENIZER_CACHE[repo_id] = effective(repo_id)
        return _TOKENIZER_CACHE[repo_id]


def clear_layer2_models() -> None:
    """Test hook: forget every cached desklib model/tokenizer."""
    with _DETECTOR_LOCK:
        _MODEL_CACHE.clear()
        _TOKENIZER_CACHE.clear()
