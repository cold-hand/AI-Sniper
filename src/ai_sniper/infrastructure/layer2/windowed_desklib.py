"""Windowed layer-2 scoring: desklib per window, calibrated per sentence.

Windows come from ``domain.layer4.windows`` (word-based, sentence-bounded).
Desklib logits for all windows run in ONE batched forward pass through the
same ``DesklibTorchModel`` the plain method uses. The segment calibrator
(one-variable logistic on the raw logit) maps each window to P(window is AI);
a sentence's probability is the average over its covering windows and the
document's ``estimated_ai_share`` is the word-weighted share above threshold.
"""

from __future__ import annotations

import math

from ai_sniper.domain.layer4.method import SentenceScore, WindowedDetectionMethod, WindowedDocumentResult
from ai_sniper.domain.layer4.windows import (
    WindowedDocument,
    build_windows,
    sentence_values,
    share_above_threshold,
    split_sentences,
)


class WindowedDesklibMethod(WindowedDetectionMethod):
    """Batched desklib windows + segment calibration -> sentence scores."""

    def __init__(
        self,
        tokenizer,
        model,
        *,
        segment_bias: float,
        segment_weight: float,
        window_words: int = 120,
        stride_words: int = 60,
        share_threshold: float = 0.5,
        normalizer=None,
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self._segment_bias = float(segment_bias)
        self._segment_weight = float(segment_weight)
        self._window_words = int(window_words)
        self._stride_words = int(stride_words)
        self._share_threshold = float(share_threshold)
        self._normalizer = normalizer or (lambda text: text)

    def inspect_document(self, text: str) -> WindowedDocumentResult:
        normalized = self._normalizer(text)
        sentences = split_sentences(normalized)
        if not sentences:
            raise ValueError("text must contain at least one non-empty sentence")
        windows = build_windows(
            sentences,
            window_words=self._window_words,
            stride_words=self._stride_words,
        )
        rows, masks = [], []
        for window in windows:
            token_ids = self._tokenizer.encode(window.text)
            if not token_ids:
                raise ValueError("a window produced no tokens")
            rows.append(token_ids)
            masks.append([1] * len(token_ids))
        logits = self._model.logits_for(rows, masks)
        probabilities = [self._sigmoid(self._segment_bias + self._segment_weight * logit) for logit in logits]
        sentence_probabilities = sentence_values(WindowedDocument(sentences=sentences, windows=windows), probabilities)
        sentence_scores = [
            SentenceScore(text=sentence.text, ai_probability=probability)
            for sentence, probability in zip(sentences, sentence_probabilities)
        ]
        share = share_above_threshold(sentences, sentence_probabilities, threshold=self._share_threshold)
        return WindowedDocumentResult(
            window_logits=[float(logit) for logit in logits],
            sentence_scores=sentence_scores,
            estimated_ai_share=share,
            window_config={"words": self._window_words, "stride": self._stride_words},
        )

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)
