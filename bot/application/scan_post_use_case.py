"""Application use case: scan incoming Reddit posts and dispatch multi-channel alerts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Sequence

from bot.application.ports import AlertNotifierPort, ScoringClientPort
from bot.domain.models import AlertChannel, AlertDecision, InspectionScore, PostSubmission
from bot.domain.policy import DEFAULT_ALERT_THRESHOLD, evaluate_score, extract_scannable_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeliveryReceipt:
    channel: AlertChannel
    reference: str


@dataclass(frozen=True)
class DeliveryFailure:
    channel: AlertChannel
    error: Exception


@dataclass(frozen=True)
class ScanOutcome:
    status: Literal["skipped_empty", "skipped_too_short", "below_threshold", "alert_sent", "alert_failed"]
    score: InspectionScore | None = None
    decision: AlertDecision | None = None
    deliveries: tuple[DeliveryReceipt, ...] = ()
    failures: tuple[DeliveryFailure, ...] = ()


class ScanPostUseCase:
    def __init__(
        self,
        scoring_client: ScoringClientPort,
        notifiers: Sequence[AlertNotifierPort],
        threshold: float = DEFAULT_ALERT_THRESHOLD,
    ) -> None:
        self._scoring_client = scoring_client
        self._notifiers = list(notifiers)
        self._threshold = threshold

    def execute(self, post: PostSubmission) -> ScanOutcome:
        text = extract_scannable_text(post.body)
        if text is None:
            logger.info("Skipping post %s: empty body.", post.id)
            return ScanOutcome(status="skipped_empty")

        score = self._scoring_client.inspect(text)
        if score is None:
            logger.info("Skipping post %s: text too short for AI-Sniper.", post.id)
            return ScanOutcome(status="skipped_too_short")

        decision = evaluate_score(score, self._threshold)
        if not decision.should_alert:
            logger.info(
                "Post %s below threshold (overall=%.1f%%, share=%s).",
                post.id,
                score.ai_likelihood,
                f"{score.estimated_ai_share:.1f}%" if score.estimated_ai_share is not None else "n/a",
            )
            return ScanOutcome(status="below_threshold", score=score, decision=decision)

        deliveries: list[DeliveryReceipt] = []
        failures: list[DeliveryFailure] = []
        for notifier in self._notifiers:
            try:
                ref = notifier.notify(post, score, decision)
                deliveries.append(DeliveryReceipt(channel=notifier.channel, reference=ref))
                logger.info("Sent %s alert (%s) for post %s.", notifier.channel, ref, post.id)
            except Exception as exc:  # noqa: BLE001
                failures.append(DeliveryFailure(channel=notifier.channel, error=exc))
                logger.exception("Failed to send %s alert for post %s.", notifier.channel, post.id)

        status: Literal["alert_sent", "alert_failed"] = "alert_sent" if deliveries else "alert_failed"
        return ScanOutcome(
            status=status,
            score=score,
            decision=decision,
            deliveries=tuple(deliveries),
            failures=tuple(failures),
        )
