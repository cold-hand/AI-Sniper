"""Concrete alert notifier adapters: PRAW Modmail, Discord webhook, and Slack webhook."""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from bot.domain.models import AlertChannel, AlertDecision, InspectionScore, PostSubmission
from bot.domain.policy import (
    format_discord_payload,
    format_modmail_alert,
    format_slack_payload,
)
from bot.infrastructure.ai_sniper_client import HttpClientLike


class PrawSubredditLike(Protocol):
    def message(self, subject: str, message: str) -> Any: ...


class PrawRedditLike(Protocol):
    def subreddit(self, display_name: str) -> PrawSubredditLike: ...


class PrawModmailNotifier:
    channel: AlertChannel = "modmail"

    def __init__(self, reddit: PrawRedditLike) -> None:
        self._reddit = reddit

    def notify(
        self,
        post: PostSubmission,
        score: InspectionScore,
        decision: AlertDecision,
    ) -> str:
        alert = format_modmail_alert(post, score, decision)
        self._reddit.subreddit(post.subreddit_name).message(alert.subject, alert.body_markdown)
        return f"modmail:r/{post.subreddit_name}"


class DiscordWebhookNotifier:
    channel: AlertChannel = "discord"

    def __init__(
        self,
        webhook_url: str,
        timeout_s: float = 15.0,
        http_client: HttpClientLike | None = None,
    ) -> None:
        cleaned = webhook_url.strip()
        if not cleaned.startswith("https://discord.com/api/webhooks/"):
            raise ValueError("Discord webhook URL must start with https://discord.com/api/webhooks/")
        self._webhook_url = cleaned
        self._timeout_s = timeout_s
        self._http = http_client or httpx.Client()

    def notify(
        self,
        post: PostSubmission,
        score: InspectionScore,
        decision: AlertDecision,
    ) -> str:
        payload = format_discord_payload(post, score, decision)
        response = self._http.post(
            self._webhook_url,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=self._timeout_s,
        )
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(
                f"Discord webhook failed with HTTP {response.status_code}: {response.text[:200]}"
            )
        return f"discord:{response.status_code}"


class SlackWebhookNotifier:
    channel: AlertChannel = "slack"

    def __init__(
        self,
        webhook_url: str,
        timeout_s: float = 15.0,
        http_client: HttpClientLike | None = None,
    ) -> None:
        cleaned = webhook_url.strip()
        if not cleaned.startswith("https://hooks.slack.com/services/"):
            raise ValueError("Slack webhook URL must start with https://hooks.slack.com/services/")
        self._webhook_url = cleaned
        self._timeout_s = timeout_s
        self._http = http_client or httpx.Client()

    def notify(
        self,
        post: PostSubmission,
        score: InspectionScore,
        decision: AlertDecision,
    ) -> str:
        payload = format_slack_payload(post, score, decision)
        response = self._http.post(
            self._webhook_url,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=self._timeout_s,
        )
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(
                f"Slack webhook failed with HTTP {response.status_code}: {response.text[:200]}"
            )
        return f"slack:{response.status_code}"


class ConsoleNotifier:
    """Fallback/local testing notifier that logs flagged posts to stdout."""

    channel: AlertChannel = "modmail"

    def notify(
        self,
        post: PostSubmission,
        score: InspectionScore,
        decision: AlertDecision,
    ) -> str:
        alert = format_modmail_alert(post, score, decision)
        print(f"\n=== {alert.subject} ===\n{alert.body_markdown}\n")
        return f"console:{post.id}"
