import torch

from ai_sniper.infrastructure.layer2 import DesklibDetectionMethod, DesklibTorchModel


def make_tokenizer():
    """Ids are deterministic positions: [CLS] + words + [SEP] -> [0..n+1]."""

    class FakeTokenizer:
        def encode(self, text: str):
            words = [] if text == "" else text.split(" ")
            return list(range(len(words) + 2))

    return FakeTokenizer()


class RecordingModel:
    """Returns scripted window logits and records every call."""

    def __init__(self, scripted):
        self.scripted = scripted
        self.input_rows: list[list[list[int]]] = []
        self.mask_rows: list[list[list[int]]] = []

    def logits_for(self, input_rows, attention_rows):
        self.input_rows.append([list(row) for row in input_rows])
        self.mask_rows.append([list(row) for row in attention_rows])
        return [self.scripted[i % len(self.scripted)] for i in range(len(input_rows))]


def make_method(model: RecordingModel, *, window=8, stride=4):
    return DesklibDetectionMethod(
        tokenizer=make_tokenizer(),
        model=model,
        window_tokens=window,
        window_stride=stride,
    )


def test_short_text_returns_the_single_window_logit():
    model = RecordingModel([0.75])
    score = make_method(model).inspect("a b c d")
    assert score == 0.75


def test_model_runs_exactly_once_per_inspect_for_short_text():
    model = RecordingModel([0.5])
    make_method(model).inspect("a b c d")
    assert len(model.input_rows) == 1
    assert len(model.input_rows[0]) == 1


def test_long_text_is_the_mean_of_sliding_window_logits():
    # 11 words -> 13 ids; window 8, stride 4 -> starts 0, 4, 8 => windows
    # [0:8], [4:12], [8:13] -> 3 windows.
    model = RecordingModel([1.0, 2.0, 6.0])
    score = make_method(model).inspect(" ".join(["w"] * 11))
    assert score == 3.0


def test_long_text_batches_all_windows_into_one_model_call():
    model = RecordingModel([1.0, 2.0, 6.0])
    make_method(model).inspect(" ".join(["w"] * 11))
    assert len(model.input_rows) == 1
    assert len(model.input_rows[0]) == 3


def test_window_rows_are_exact_id_slices():
    model = RecordingModel([0.0])
    make_method(model).inspect(" ".join(["w"] * 11))
    rows = model.input_rows[0]
    assert rows[0] == list(range(0, 8))
    assert rows[1] == list(range(4, 12))
    assert rows[2] == list(range(8, 13))


def test_masks_are_all_ones_and_match_row_lengths():
    model = RecordingModel([0.0])
    make_method(model).inspect(" ".join(["w"] * 11))
    masks = model.mask_rows[0]
    assert masks[0] == [1] * 8
    assert masks[1] == [1] * 8
    assert masks[2] == [1] * 5


def test_windows_at_window_and_stride_boundaries():
    model = RecordingModel([0.5, 0.25])
    method = make_method(model, window=8, stride=4)
    # exactly 6 words -> 8 ids -> a single window
    assert method.inspect(" ".join(["w"] * 6)) == 0.5
    assert len(model.input_rows) == 1 and len(model.input_rows[0]) == 1

    # 7 words -> 9 ids -> starts 0 and 4 -> two windows
    assert method.inspect(" ".join(["w"] * 7)) == (0.5 + 0.25) / 2


def test_text_longer_than_real_window_uses_window_size():
    model = RecordingModel([1.0, 2.0])
    method = make_method(model, window=1024, stride=512)
    # 1023 words -> 1025 ids -> starts 0 and 512 -> two windows
    method.inspect(" ".join(["w"] * 1023))
    assert len(model.input_rows[0]) == 2
    assert model.mask_rows[0][0] == [1] * 1024
    assert model.mask_rows[0][1] == [1] * (1025 - 512)


def test_torch_model_converts_rows_to_padded_batch_tensors():
    calls = []

    class FakeModule:
        def __call__(self, input_ids, attention_mask):
            calls.append((input_ids.detach().clone(), attention_mask.detach().clone()))
            return torch.tensor([[0.5], [-1.25]])

    adaptor = DesklibTorchModel(FakeModule(), pad_token_id=0)
    logits = adaptor.logits_for([[1, 2], [3, 4, 5]], [[1, 1], [1, 1, 1]])
    assert logits == [0.5, -1.25]

    sent_ids, sent_mask = calls[0]
    assert sent_ids.dtype == torch.long and sent_mask.dtype == torch.long
    assert sent_ids.tolist() == [[1, 2, 0], [3, 4, 5]]
    assert sent_mask.tolist() == [[1, 1, 0], [1, 1, 1]]


def test_torch_model_moves_tensors_to_the_module_device():
    received = []

    class FakeModule:
        def __call__(self, input_ids, attention_mask):
            received.append((input_ids, attention_mask))
            return torch.tensor([[2.0]])

    adaptor = DesklibTorchModel(FakeModule(), pad_token_id=0, device=torch.device("cpu"))
    assert adaptor.logits_for([[1, 2]], [[1, 1]]) == [2.0]
    assert received[0][0].device == torch.device("cpu")
