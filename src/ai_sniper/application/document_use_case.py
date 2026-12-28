"""Document-level use case: windowed features + whole-document layers.

Extends the classic ensemble with layer-4 window aggregates
(window_logit_mean/p90/std, estimated_ai_share from calibrated sentence
probabilities) while layer-1/2/3 document features (binoculars, stylometry,
llm_judge, llm_judge_secondary) run ONCE on the full text. When ``windowed``
is ``None`` (cloud-only mode), all registered document methods run in parallel
and review flagging uses ``ai_likelihood > likelihood_review_threshold``
(moderator review only, never auto-label).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
    judge_reasoning: str | None = None

    @property
    def flag_for_review(self) -> bool:
        return bool(self.review_policy.get("flag_for_review", False))


LIKELY_REVIEW_THRESHOLD = 65.0


def _score_method(name: str, method: DetectionMethod, text: str) -> tuple[dict[str, float], str | None]:
    """Run one document method; judge adapters return (score, specificity, reason)."""
    if name.startswith("llm_judge") and hasattr(method, "inspect_rich"):
        score, specificity, reason = method.inspect_rich(text)  # type: ignore[attr-defined]
        return {name: score, f"{name}_specificity": specificity}, (reason or None)
    return {name: method.inspect(text)}, None


class InspectDocumentUseCase:
    """Layer-4 or cloud-only dual-judge ensemble -> moderator-review verdict."""

    def __init__(
        self,
        windowed: WindowedDetectionMethod | None,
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
        if self._windowed is not None:
            document = self._windowed.inspect_document(text)
            layer_scores: dict[str, float] = dict(document.document_features())
            estimated_ai_share = document.estimated_ai_share
            sentence_scores = [
                {"text": s.text, "ai_probability": round(s.ai_probability, 4)}
                for s in document.sentence_scores
            ]
            window_config = dict(document.window_config)
        else:
            layer_scores = {}
            estimated_ai_share = 0.0
            sentence_scores = []
            window_config = {"mode": "cloud_only"}

        pending = [(name, method) for name, method in self._methods.items() if name not in layer_scores]
        judge_reasons: dict[str, str] = {}
        if self._windowed is None and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                futures = [(name, pool.submit(_score_method, name, method, text)) for name, method in pending]
                for name, future in futures:
                    try:
                        scores_part, reason = future.result()
                        layer_scores.update(scores_part)
                        if reason:
                            judge_reasons[name] = reason
                    except Exception:  # noqa: BLE001 - a dead layer must never 500 the ensemble
                        continue
        else:
            for name, method in pending:
                try:
                    scores_part, reason = _score_method(name, method, text)
                    layer_scores.update(scores_part)
                    if reason:
                        judge_reasons[name] = reason
                except Exception:  # noqa: BLE001 - a dead layer must never 500 the ensemble
                    continue

        if not layer_scores:
            raise ValueError("all layer methods failed; refusing to score the ensemble")
        score = self._scorer.evaluate(layer_scores)
        if self._windowed is not None:
            review_policy = {
                "flag_for_review": (
                    score.ai_likelihood > self._likelihood_review_threshold
                    and estimated_ai_share >= self._share_review_threshold
                ),
                "rule": (
                    "flag when ai_likelihood > "
                    f"{self._likelihood_review_threshold:g} and estimated_ai_share >= "
                    f"{self._share_review_threshold:g} (review, never auto-label)"
                ),
                "share_review_threshold": self._share_review_threshold,
                "likelihood_review_threshold": self._likelihood_review_threshold,
            }
        else:
            review_policy = {
                "flag_for_review": score.ai_likelihood > self._likelihood_review_threshold,
                "rule": (
                    "flag when ai_likelihood > "
                    f"{self._likelihood_review_threshold:g} "
                    "(cloud-only dual judge, moderator review only, never auto-label)"
                ),
                "likelihood_review_threshold": self._likelihood_review_threshold,
            }
        judge_reasoning = "; ".join(f"{name}: {reason}" for name, reason in judge_reasons.items()) or None
        return DocumentResult(
            ai_likelihood=score.ai_likelihood,
            verdict=score.verdict,
            layer_scores=layer_scores,
            estimated_ai_share=estimated_ai_share,
            sentence_scores=sentence_scores,
            window_config=window_config,
            review_policy=review_policy,
            judge_reasoning=judge_reasoning,
        )
