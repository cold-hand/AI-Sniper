import math

import pytest

from ai_sniper.infrastructure.layer2.windowed_desklib import WindowedDesklibMethod


class FakeTokenizer:
    """token = one per word (deterministic ids)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.calls.append(text)
        return list(range(len(text.split())))


class FakeDesklibModel:
    """Returns one constant logit per window row (by row order)."""

    def __init__(self, logits: list[float]) -> None:
        self._logits = logits
        self.batches: list[int] = []

    def logits_for(self, input_rows: list[list[int]], attention_rows: list[list[int]]) -> list[float]:
        self.batches.append(len(input_rows))
        return list(self._logits[: len(input_rows)])


def make_method(logits: list[float], *, bias: float = 0.0, weight: float = 1.0, normalizer=None):
    tokenizer = FakeTokenizer()
    model = FakeDesklibModel(logits)
    method = WindowedDesklibMethod(
        tokenizer=tokenizer,
        model=model,
        segment_bias=bias,
        segment_weight=weight,
        window_words=6,
        stride_words=3,
        normalizer=normalizer,
    )
    return method, tokenizer, model


def test_batches_all_windows_in_one_forward():
    method, _tokenizer, model = make_method([0.0] * 8)
    text = "one two three four. five six seven. eight nine ten eleven. " * 2
    result = method.inspect_document(text)
    assert model.batches == [result.window_config and len(result.window_logits)]
    assert len(model.batches) == 1  # one batched forward for all windows
    assert all(count > 1 for count in model.batches)


def test_logits_and_config_flow_through():
    logits = [2.0, -1.0, 0.5, 1.5]
    method, _tokenizer, _model = make_method(logits)
    text = (
        "w0 w1 w2 w3 w4 w5. "
        "w6 w7 w8 w9 w10 w11. "
        "w12 w13 w14 w15 w16 w17. "
        "w18 w19 w20 w21 w22 w23."
    )
    result = method.inspect_document(text)
    assert result.window_logits == logits
    assert result.window_config == {"words": 6, "stride": 3}
    assert result.window_logit_mean == pytest.approx(sum(logits) / 4)
    # linear percentile: sorted [-1, 0.5, 1.5, 2] at q=0.9 -> 1.5 + 0.7*(2-1.5)
    assert result.window_logit_p90 == pytest.approx(1.85)


def test_sentence_probabilities_are_calibrated_and_mapped():
    # window logits [0, 0]: prob = sigmoid(bias + weight*0) = 0.5 for every
    # sentence when weight=1,bias=0. With bias=1.1: sigmoid(1.1)=0.75.
    method, _tokenizer, _model = make_method([0.0] * 8, bias=1.1, weight=1.0)
    text = "first sentence here. second one follows."
    result = method.inspect_document(text)
    expected = 1.0 / (1.0 + math.exp(-1.1))
    for sentence in result.sentence_scores:
        assert sentence.ai_probability == pytest.approx(expected)


def test_estimated_share_is_word_weighted():
    # force every window probability above the 0.5 threshold
    method, _tokenizer, _model = make_method([5.0] * 8, bias=0.0, weight=1.0)
    text = "first sentence here. second sentence also here."
    result = method.inspect_document(text)
    assert result.estimated_ai_share == pytest.approx(100.0)
    # now force probabilities below threshold: negative logits with weight 1
    method_down, _tokenizer_down, _model_down = make_method([-5.0] * 8, bias=0.0, weight=1.0)
    result_down = method_down.inspect_document(text)
    assert result_down.estimated_ai_share == pytest.approx(0.0)


def test_normalizer_is_applied_before_splitting():
    seen: list[str] = []

    def normalizer(text: str) -> str:
        seen.append(text)
        return text.replace("’", "'") + " normalized."

    method, tokenizer, _model = make_method([0.0] * 8, normalizer=normalizer)
    method.inspect_document("it’s fine. ok.")
    assert seen == ["it’s fine. ok."]
    assert tokenizer.calls == ["it's fine. ok. normalized."]


def test_empty_document_raises():
    method, _tokenizer, _model = make_method([0.0])
    with pytest.raises(ValueError):
        method.inspect_document("   \n  ")
