"""Layer 2 scoring: the desklib AI text detector (DeBERTa-v3-large backbone).

Architecture per the model card (desklib/ai-text-detector-v1.01):
``DesklibAIDetectionModel`` = ``DebertaV2Model`` backbone under ``self.model``
plus ``self.classifier = nn.Linear(hidden_size, 1)``; mask-expanded mean
pooling of the last hidden states feeds the head, which emits ONE raw logit
(sigmoid is applied downstream, never inside ``inspect``).
"""

from __future__ import annotations

import torch
from transformers import DebertaV2Config, DebertaV2Model

from ai_sniper.domain.layer1 import DetectionMethod


class DesklibAIDetectionModel(torch.nn.Module):
    """Clean-room reimplementation with the checkpoint's exact parameter names.

    Submodule names ``model`` / ``classifier`` mirror the original class so the
    safetensors checkpoint loads with ``strict=True`` and no missing/unexpected
    key warnings.
    """

    def __init__(self, config: DebertaV2Config) -> None:
        super().__init__()
        self.config = config
        self.model = DebertaV2Model(config)
        self.classifier = torch.nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).to(hidden.dtype)
        summed = (hidden * mask_expanded).sum(dim=1)
        counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = summed / counts
        return self.classifier(pooled)  # [batch, 1] raw logits


class DesklibTorchModel:
    """Port object for :class:`DesklibDetectionMethod`: window rows in, logits out.

    All windows of one text are batched into a single padded forward pass, so a
    >1024-token document still costs ONE model call.
    """

    def __init__(self, module: object, *, pad_token_id: int, device: object | None = None) -> None:
        self._module = module
        self._pad_token_id = int(pad_token_id)
        if device is None:
            parameters = list(module.parameters()) if hasattr(module, "parameters") else []
            device = parameters[0].device if parameters else torch.device("cpu")
        elif isinstance(device, str):
            device = torch.device(device)
        self._device = device

    def logits_for(self, input_rows: list[list[int]], attention_rows: list[list[int]]) -> list[float]:
        if len(input_rows) != len(attention_rows):
            raise ValueError("input_rows and attention_rows must have the same length")
        width = max(len(row) for row in input_rows)
        input_ids = torch.tensor(
            [row + [self._pad_token_id] * (width - len(row)) for row in input_rows],
            dtype=torch.long,
            device=self._device,
        )
        attention_mask = torch.tensor(
            [row + [0] * (width - len(row)) for row in attention_rows],
            dtype=torch.long,
            device=self._device,
        )
        with torch.no_grad():
            logits = self._module(input_ids=input_ids, attention_mask=attention_mask)
        return [float(row[0]) for row in logits.detach().cpu().tolist()]


class DesklibDetectionMethod(DetectionMethod):
    """inspect(text) -> float: raw (pre-sigmoid) desklib logit.

    Texts up to ``window_tokens`` run as ONE window; longer texts are split
    into sliding windows (``window_stride`` between starts) and the window
    logits are mean-pooled into the returned float.
    """

    def __init__(self, tokenizer, model, *, window_tokens: int = 1024, window_stride: int = 512) -> None:
        if window_tokens < 1:
            raise ValueError("window_tokens must be at least 1")
        if not 1 <= window_stride <= window_tokens:
            raise ValueError("window_stride must be within [1, window_tokens]")
        self._tokenizer = tokenizer
        self._model = model
        self._window_tokens = window_tokens
        self._window_stride = window_stride

    def inspect(self, text: str) -> float:
        token_ids = self._tokenizer.encode(text)
        if not token_ids:
            raise ValueError("text must produce at least one token")
        windows: list[list[int]] = []
        start = 0
        while True:
            windows.append(token_ids[start : start + self._window_tokens])
            if start + self._window_tokens >= len(token_ids):
                break
            start += self._window_stride
        masks = [[1] * len(window) for window in windows]
        logits = self._model.logits_for(windows, masks)
        return sum(logits) / len(logits)
