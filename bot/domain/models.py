"""Core domain models for the AI-Sniper PRAW moderator bot (zero external dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AlertChannel = Literal["modmail", "discord", "slack"]
AlertReason = Literal["overall_likelihood", "estimated_ai_share"]


@dataclass(frozen=True)
class PostSubmission:
    id: str
    subreddit_name: str
    title: str
    body: str
    permalink: str
    author_name: str | None = None


@dataclass(frozen=True)
class InspectionScore:
    ai_likelihood: float
    estimated_ai_share: float | None
    verdict: str


@dataclass(frozen=True)
class AlertDecision:
    should_alert: bool
    threshold: float
    reasons: tuple[AlertReason, ...]


@dataclass(frozen=True)
class ModmailAlert:
    subject: str
    body_markdown: str
