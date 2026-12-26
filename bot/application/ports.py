"""Application ports (interfaces) for the AI-Sniper PRAW bot."""

from __future__ import annotations

from typing import Protocol

from bot.domain.models import (
    AlertChannel,
    AlertDecision,
    InspectionScore,
    PostSubmission,
)


class ScoringClientPort(Protocol):
    def inspect(self, text: str) -> InspectionScore | None:
        """Score text; return None when HTTP 422 indicates text is too short."""
        ...


class AlertNotifierPort(Protocol):
    @property
    def channel(self) -> AlertChannel: ...

    def notify(
        self,
        post: PostSubmission,
        score: InspectionScore,
        decision: AlertDecision,
    ) -> str: ...
