"""Unit tests for the Ollama-backed LanguageModelPort adapter."""

import math

import pytest

from ai_sniper.domain.layer1 import InsufficientTextError, PerplexityMethod, TokenObservation
from ai_sniper.infrastructure.ollama import OllamaLanguageModel


class FakeTokenizer:
    """Chunks of 3 ASCII chars; ids assigned per chunk table."""

    def __init__(self, invalid_prefixes: frozenset[str] = frozenset()):
        self._chunks = {"AAA": 1, "BBB": 2, "CCC": 3, "DDD": 4}
        self._invalid = invalid_prefixes

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [self._chunks[text[i : i + 3]] for i in range(0, len(text), 3)]

    def decode_prefix(self, token_ids: list[int], upto: int) -> str:
        text = "".join(next(c for c, i in self._chunks.items() if i == tid) for tid in token_ids[:upto])
        if text in self._invalid:
            return text + "??"  # forces a re-tokenization boundary mismatch
        return text

    def id_for_bytes(self, raw: bytes) -> int | None:
        try:
            raw.decode("ascii")
        except UnicodeDecodeError:
            return None
        return self._chunks.get(raw.decode("ascii"))


class FakeClient:
    """Records generate_raw calls and replays canned logprobs entries."""

    def __init__(self, first_tokens: list[dict]):
        self.calls: list[dict] = []
        self._first_tokens = list(first_tokens)

    def generate_raw(self, model: str, prompt: str, *, top_logprobs: int, num_predict: int = 1):
        self.calls.append({"model": model, "prompt": prompt, "top_logprobs": top_logprobs, "num_predict": num_predict})
        entry = {"top_logprobs": self._first_tokens[len(self.calls) - 1]}
        return {"logprobs": [entry]}


def entry(token: str, logprob: float) -> dict:
    return {"token": token, "logprob": logprob, "bytes": list(token.encode("ascii"))}


def test_positions_are_scored_incrementally():
    # "AAABBBAAA" -> tokens [1(AAA), 2(BBB), 1(AAA)]; two scored positions.
    client = FakeClient(
        [
            [entry("BBB", -0.5), entry("CCC", -2.0), entry("XYZ", -9.0)],
            [entry("CCC", -0.2), entry("AAA", -3.0)],
        ]
    )
    adapter = OllamaLanguageModel(
        client=client, tokenizer=FakeTokenizer(), model_name="qwen2.5:3b", top_logprobs=20
    )

    stats = adapter.next_token_stats("AAABBBAAA")

    got = [(c["prompt"], c["top_logprobs"], c["num_predict"], c["model"]) for c in client.calls]
    assert got == [("AAA", 20, 1, "qwen2.5:3b"), ("AAABBB", 20, 1, "qwen2.5:3b")]
    assert stats[0].ranked == ((2, -0.5), (3, -2.0))  # unresolvable XYZ is dropped
    assert stats[0].tail_floor == -9.0  # floor comes from the raw ranked list
    assert stats[0].next_token_id == 2
    assert stats[0].actual_logprob == -0.5
    assert stats[1].ranked == ((3, -0.2), (1, -3.0))
    assert stats[1].tail_floor == -3.0
    assert stats[1].next_token_id == 1  # third token of "AAABBBAAA" is AAA again
    assert stats[1].actual_logprob == -3.0


def test_unseen_actual_token_gets_none_and_floor_is_raw_last():
    client = FakeClient([[entry("CCC", -0.1), entry("BBB", -1.0)]])
    adapter = OllamaLanguageModel(
        client=client, tokenizer=FakeTokenizer(), model_name="m", top_logprobs=20
    )
    # "AAADDD" -> [1(AAA), 4(DDD)]; DDD is not among the returned candidates.
    stats = adapter.next_token_stats("AAADDD")
    assert stats[0].actual_logprob is None
    assert stats[0].next_token_id == 4
    assert stats[0].tail_floor == -1.0


def test_boundary_mismatch_positions_are_skipped():
    # "AAABBBCCC" -> 3 tokens; position 1 (prefix "AAA") is unscoreable and
    # skipped, position 2 (prefix "AAABBB") is scored normally.
    client = FakeClient([[entry("CCC", -0.2)], [entry("BBB", -0.5)]])
    adapter = OllamaLanguageModel(
        client=client,
        tokenizer=FakeTokenizer(invalid_prefixes=frozenset({"AAA"})),
        model_name="m",
        top_logprobs=20,
    )
    stats = adapter.next_token_stats("AAABBBCCC")
    assert [o.next_token_id for o in stats] == [3]
    assert client.calls[0]["prompt"] == "AAABBB"  # only the valid prefix was sent


def test_short_text_raises_domain_error():
    adapter = OllamaLanguageModel(client=FakeClient([]), tokenizer=FakeTokenizer(), model_name="m")
    with pytest.raises(InsufficientTextError):
        adapter.next_token_stats("AAA")  # tokenizes to a single token
    with pytest.raises(InsufficientTextError):
        adapter.next_token_stats("")


def test_long_text_is_truncated_to_max_observed():
    client = FakeClient([[entry("BBB", -0.5)], [entry("CCC", -0.2)]])
    adapter = OllamaLanguageModel(
        client=client, tokenizer=FakeTokenizer(), model_name="m", top_logprobs=20, max_token_observed=3
    )
    # "AAABBBCCCDDD" -> 4 tokens, truncated to 3 -> two positions only.
    stats = adapter.next_token_stats("AAABBBCCCDDD")
    assert len(client.calls) == 2
    assert [o.next_token_id for o in stats] == [2, 3]


def test_adapter_feeds_perplexity_method_end_to_end():
    client = FakeClient([[entry("BBB", -0.5)], [entry("CCC", -0.2)]])
    adapter = OllamaLanguageModel(client=client, tokenizer=FakeTokenizer(), model_name="m")
    method = PerplexityMethod(model=adapter)  # type: ignore[arg-type]
    score = method.inspect("AAABBBCCC")
    assert score == pytest.approx((0.5 + 0.2) / 2)
