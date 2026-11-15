"""Document-level use case: windowed features + whole-document layers.

Extends the classic ensemble with layer-4 window aggregates
(window_logit_mean/p90/std, estimated_ai_share from calibrated sentence
probabilities) while layer-1/2/3 document features (binoculars, stylometry,
llm_judge, llm_judge_specificity) run ONCE on the full text. The judge keeps a
single Ollama call: ``inspect_rich`` returns both scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_sniper.domain.ensemble import EnsembleScorer
from ai_sniper.domain.layer1 import DetectionMethod
from ai_sniper.domain.layer4.method import ESTIMATED_AI_SHARE, WINDOW_LOGIT_MEAN, WINDOW_LOGIT_P90, WINDOW_LOGIT_STD, WindowedDetectionMethod


@dataclass(frozen=True)
class DocumentResult:
    ai_likelihood: float
    verdict: str
    layer_scores: dict[str, float]
    estimated_ai_share: float
    sentence_scores: list[dict[str, Any]] = field(default_factory=list)
    window_config: dict[str, Any] = field(default_factory=dict)
    review_policy: dict[str, Any] = field(default_factory=dict)

    @property
    def flag_for_review(self) -> bool:
        return bool(self.review_policy.get("flag_for_review", False))


LIKELY_REVIEW_THRESHOLD = 65.0


class InspectDocumentUseCase:
    """Layer-4 ensemble: windowed + document features -> policy-aligned verdict."""

    def __init__(
        self,
        windowed: WindowedDetectionMethod,
        methods: dict[str, DetectionMethod],
        scorer: EnsembleScorer,
        *,
        share_review_threshold: float = 70.0,
        likelihood_review_threshold: float = LIKELY_REVIEW_THRESHOLD,
    ) -> None:
        if not methods:
            raise ValueError("document ensemble needs at least one method")
        self._windowed = windowed
        self._methods = dict(methods)
        self._scorer = scorer
        self._share_review_threshold = float(share_review_threshold)
        self._likelihood_review_threshold = float(likelihood_review_threshold)

    def execute(self, text: str) -> DocumentResult:
        document = self._windowed.inspect_document(text)
        layer_scores: dict[str, float] = dict(document.document_features())
        for name, method in self._methods.items():
            if name in layer_scores:
                continue
            try:
                if name == "llm_judge" and hasattr(method, "inspect_rich"):
                    score, specificity = method.inspect_rich(text)  # type: ignore[attr-defined]
                    layer_scores["llm_judge"] = score
                    layer_scores["llm_judge_specificity"] = specificity
                else:
                    layer_scores[name] = method.inspect(text)
            except Exception:  # noqa: BLE001 - a dead layer must never 500 the ensemble
                continue
        if not layer_scores:
            raise ValueError("all layer methods failed; refusing to score the ensemble")
        score = self._scorer.evaluate(layer_scores)
        return DocumentResult(
            ai_likelihood=score.ai_likelihood,
            verdict=score.verdict,
            layer_scores=layer_scores,
            estimated_ai_share=document.estimated_ai_share,
            sentence_scores=[{"text": s.text, "ai_probability": round(s.ai_probability, 4)} for s in document.sentence_scores],
            window_config=dict(document.window_config),
            review_policy={
                "flag_for_review": (
                    score.ai_likelihood > self._likelihood_review_threshold
                    and document.estimated_ai_share >= self._share_review_threshold
                ),
                "rule": (
                    "flag when ai_likelihood > "
                    f"{self._likelihood_review_threshold:g} and estimated_ai_share >= "
                    f"{self._share_review_threshold:g} (review, never auto-label)"
                ),
                "share_review_threshold": self._share_review_threshold,
                "likelihood_review_threshold": self._likelihood_review_threshold,
            },
        )
