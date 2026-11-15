"""Local tokenization for prefix construction and token-id resolution.

The adapter needs to (a) build decoded prompt prefixes that re-tokenize to
exactly the original token sequence and (b) map Ollama's returned token
bytes back to token ids. Ollama exposes no tokenize/detokenize endpoints
(verified on 0.40.16), so we ship the small tokenizer-only files of the
same model family via huggingface_hub; no model weights are downloaded.
"""

from __future__ import annotations

from typing import Protocol

TOKENIZER_CACHE_REPO = "Qwen/Qwen2.5-3B"
_ALLOW_PATTERNS = ["tokenizer.json"]


class TokenizerService(Protocol):
    """What the Ollama adapter needs from a tokenizer."""

    def encode(self, text: str) -> list[int]: ...

    def decode_prefix(self, token_ids: list[int], upto: int) -> str: ...

    def id_for_bytes(self, raw: bytes) -> int | None: ...


class LocalTokenizer:
    """Qwen2.5 byte-level BPE tokenizer served from its tokenizer.json."""

    def __init__(self, tokenizer) -> None:  # tokenizers.Tokenizer
        self._tokenizer = tokenizer
        self._bytes_to_id: dict[bytes, int] = {}
        self._build_bytes_table()

    def encode(self, text: str) -> list[int]:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return list(encoding.ids)

    def decode_prefix(self, token_ids: list[int], upto: int) -> str:
        return self._tokenizer.decode(list(token_ids[:upto]), skip_special_tokens=False)

    def id_for_bytes(self, raw: bytes) -> int | None:
        return self._bytes_to_id.get(raw)

    def _build_bytes_table(self) -> None:
        vocab: dict[str, int] = self._tokenizer.get_vocab(with_added_tokens=False)
        ids = sorted(set(vocab.values()))
        strings = self._tokenizer.decode_batch([[token_id] for token_id in ids])
        for token_id, text in zip(ids, strings):
            try:
                self._bytes_to_id[text.encode("utf-8")] = token_id
            except UnicodeEncodeError:  # pragma: no cover - defensive
                continue


def load_local_tokenizer(repo_id: str = TOKENIZER_CACHE_REPO, cache_dir: str | None = None) -> LocalTokenizer:
    """Download (once, cached) the tokenizer.json of ``repo_id`` and load it."""
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    snapshot = snapshot_download(repo_id=repo_id, allow_patterns=_ALLOW_PATTERNS, cache_dir=cache_dir)
    return LocalTokenizer(Tokenizer.from_file(f"{snapshot}/tokenizer.json"))
