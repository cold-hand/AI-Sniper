"""Unit tests for the HuggingFace LanguageModelPort adapter.

The adapter must run ONE forward pass per model, compute exact full-vocab
log-softmax float32 values, and emit domain TokenObservations aligned with
the local tokenization. HF model/tokenizer are fakes (IoC rule).
"""

import math

import pytest
import torch

from ai_sniper.domain.layer1 import InsufficientTextError
from ai_sniper.infrastructure.huggingface import HuggingFaceLanguageModel

VOCAB = 8


class FakeTokenizer:
    """3-char chunks; ids are row indices into the fake logits table."""

    CHUNKS = {"AAA": 0, "BBB": 1, "CCC": 2, "DDD": 3, "EEE": 4}

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs) -> list[int]:
        if not text:
            return []
        return [self.CHUNKS[text[i : i + 3]] for i in range(0, len(text), 3)]


class FakeOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class FakeCausalLM:
    """Callable HF model stand-in over a table of per-position log-probs.

    log_probs[i] is the distribution BEFORE token i+1. Passing unnormalized
    log-prob rows as logits keeps log_softmax(logits) == the row itself when
    the underlying probs sum to one.
    """

    device = torch.device("cpu")

    def __init__(self, log_probs: list[list[float]]):
        self._table = torch.tensor(log_probs, dtype=torch.float32)
        self.calls = 0
        self.seen_shapes: list[tuple[int, ...]] = []

    def __call__(self, input_ids: torch.Tensor, **kwargs) -> FakeOutput:
        self.calls += 1
        self.seen_shapes.append(tuple(input_ids.shape))
        length = int(input_ids.shape[1])
        table = self._table
        if table.shape[0] < length:
            padding = table[-1:].repeat(length - table.shape[0], 1)
            table = torch.cat([table, padding], dim=0)
        return FakeOutput(table[:length].unsqueeze(0))


def log_probs_row(probs_by_id: dict[int, float]) -> list[float]:
    # Rows must be log-probs of a normalized distribution: missing tokens are
    # -inf logits so log_softmax(logits) reproduces the row exactly.
    row = [float("-inf")] * VOCAB
    total = sum(probs_by_id.values())
    assert total > 0
    for token_id, prob in probs_by_id.items():
        row[token_id] = math.log(prob / total)
    return row


def make_model(positions: list[dict[int, float]]) -> FakeCausalLM:
    return FakeCausalLM([log_probs_row(pos) for pos in positions])


def build_adapter(model: FakeCausalLM, top_k: int = 1000, max_token_observed: int = 512) -> HuggingFaceLanguageModel:
    return HuggingFaceLanguageModel(
        tokenizer=FakeTokenizer(),
        model=model,
        top_k=top_k,
        max_token_observed=max_token_observed,
    )


def test_single_forward_pass_per_text():
    # "AAABBB" -> tokens [0,1]; one position; the model must be called once.
    model = make_model([{0: 0.5, 1: 0.5}])
    stats = build_adapter(model).next_token_stats("AAABBB")
    assert model.calls == 1
    assert len(stats) == 1


def test_positions_align_with_actual_next_token_ids():
    model = make_model(
        [
            {0: 0.5, 1: 0.5},
            {1: 0.9, 2: 0.1},
            {2: 0.4, 3: 0.6},
        ]
    )
    stats = build_adapter(model).next_token_stats("AAABBBCCCDDD")  # ids [0,1,2,3]
    assert [obs.next_token_id for obs in stats] == [1, 2, 3]
    assert model.calls == 1


def test_actual_log_prob_is_exact_from_full_vocab_softmax():
    # Actual token BBB (prob 0.25) - the exact log-prob, no support truncation.
    model = make_model([{0: 0.5, 1: 0.25, 2: 0.125, 3: 0.0625, 4: 0.0625}])
    stats = build_adapter(model).next_token_stats("AAABBB")
    assert stats[0].actual_logprob == pytest.approx(math.log(0.25))
    assert stats[0].next_token_id == 1


def test_actual_log_prob_exact_even_outside_top_k():
    model = make_model([{0: 0.90, 7: 0.06, 1: 0.04}])
    stats = build_adapter(model, top_k=2).next_token_stats("AAABBB")  # BBB=1 outside top-2
    assert len(stats[0].ranked) == 2
    assert stats[0].next_token_id == 1
    assert stats[0].actual_logprob == pytest.approx(math.log(0.04))


def test_ranked_sorted_desc_and_tail_floor_is_support_low():
    model = make_model([{0: 0.5, 1: 0.25, 2: 0.125, 3: 0.0625, 4: 0.0625}])
    stats = build_adapter(model, top_k=4).next_token_stats("AAABBB")
    ranked = stats[0].ranked
    assert [token_id for token_id, _ in ranked] == [0, 1, 2, 3]
    assert ranked[0][1] == pytest.approx(math.log(0.5))
    assert stats[0].tail_floor == pytest.approx(math.log(0.0625))


def test_short_text_raises_domain_error():
    model = make_model([{0: 1.0}])
    adapter = build_adapter(model)
    with pytest.raises(InsufficientTextError):
        adapter.next_token_stats("AAA")  # one token


def test_long_text_is_truncated_to_max_token_observed():
    model = make_model([{0: 0.5, 1: 0.5}] * 5)
    adapter = build_adapter(model, max_token_observed=3)
    # "AAABBBCCC" -> 3 ids truncated; two positions; single pass over 3 rows.
    stats = adapter.next_token_stats("AAABBBCCC")
    assert [obs.next_token_id for obs in stats] == [1, 2]
    assert model.seen_shapes[-1][1] == 3


def test_unseen_tail_floor_used_by_domain_math():
    from ai_sniper.domain.layer1 import PerplexityMethod

    # Actual token has prob 1e-9 (well outside top-2) yet must stay exact.
    model = make_model([{0: 1.0 - 1e-9, 1: 1e-9}])
    method = PerplexityMethod(model=build_adapter(model, top_k=1))  # type: ignore[arg-type]
    assert method.inspect("AAABBB") == pytest.approx(-math.log(1e-9))
