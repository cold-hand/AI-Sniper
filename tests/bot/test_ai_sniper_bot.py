"""Unit tests for the AI-Sniper PRAW bot (domain, application, and infrastructure)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest

from bot.application.scan_post_use_case import ScanPostUseCase
from bot.domain.models import AlertDecision, InspectionScore, PostSubmission
from bot.domain.policy import (
    DEFAULT_ALERT_THRESHOLD,
    MAX_TEXT_LENGTH,
    build_post_url,
    evaluate_score,
    extract_scannable_text,
    format_discord_payload,
    format_modmail_alert,
    format_slack_payload,
)
from bot.infrastructure.ai_sniper_client import HttpAiSniperClient
from bot.infrastructure.notifiers import (
    DiscordWebhookNotifier,
    PrawModmailNotifier,
    SlackWebhookNotifier,
)


@dataclass
class _FakeResponse:
    status_code: int
    payload: Any = None
    text: str = ""

    def json(self) -> Any:
        return self.payload


SAMPLE_POST = PostSubmission(
    id="abc123",
    subreddit_name="testsub",
    title="Essay on AI",
    body="This is a full-length post body for AI-Sniper testing.",
    permalink="/r/testsub/comments/abc123/essay_on_ai/",
    author_name="poster1",
)


def test_domain_extract_and_evaluate() -> None:
    assert extract_scannable_text(None) is None
    assert extract_scannable_text("   \n ") is None
    assert extract_scannable_text("  hi  ") == "hi"
    assert len(extract_scannable_text("x" * (MAX_TEXT_LENGTH + 100)) or "") == MAX_TEXT_LENGTH

    assert DEFAULT_ALERT_THRESHOLD == 65.0
    below = evaluate_score(InspectionScore(64.9, 64.9, "uncertain"))
    assert below.should_alert is False

    by_overall = evaluate_score(InspectionScore(65.0, 10.0, "uncertain"))
    assert by_overall.should_alert is True
    assert by_overall.reasons == ("overall_likelihood",)

    by_share = evaluate_score(InspectionScore(30.0, 65.0, "uncertain"))
    assert by_share.should_alert is True
    assert by_share.reasons == ("estimated_ai_share",)


def test_domain_formatters() -> None:
    score = InspectionScore(87.3, 43.8, "likely")
    decision = evaluate_score(score)

    assert build_post_url("/r/testsub/comments/abc123/") == "https://www.reddit.com/r/testsub/comments/abc123/"

    modmail = format_modmail_alert(SAMPLE_POST, score, decision)
    assert "87.3%" in modmail.subject
    assert "43.8%" in modmail.body_markdown
    assert "https://www.reddit.com/r/testsub/comments/abc123/essay_on_ai/" in modmail.body_markdown
    assert "likely to be AI generated" in modmail.body_markdown

    discord = format_discord_payload(SAMPLE_POST, score, decision)
    assert discord["embeds"][0]["url"] == "https://www.reddit.com/r/testsub/comments/abc123/essay_on_ai/"

    slack = format_slack_payload(SAMPLE_POST, score, decision)
    assert "87.3%" in slack["text"]
    assert len(slack["blocks"]) == 3


def test_scan_use_case_multi_channel_and_isolation() -> None:
    scorer = MagicMock()
    scorer.inspect.return_value = InspectionScore(85.0, 60.0, "likely")

    failing_notifier = MagicMock()
    failing_notifier.channel = "discord"
    failing_notifier.notify.side_effect = RuntimeError("discord down")

    ok_notifier = MagicMock()
    ok_notifier.channel = "modmail"
    ok_notifier.notify.return_value = "modmail:r/testsub"

    use_case = ScanPostUseCase(scorer, [failing_notifier, ok_notifier], threshold=50.0)
    outcome = use_case.execute(SAMPLE_POST)

    assert outcome.status == "alert_sent"
    assert len(outcome.deliveries) == 1
    assert outcome.deliveries[0].channel == "modmail"
    assert len(outcome.failures) == 1
    assert outcome.failures[0].channel == "discord"


def test_scan_use_case_skips_empty_and_too_short() -> None:
    scorer = MagicMock()
    notifier = MagicMock()
    use_case = ScanPostUseCase(scorer, [notifier])

    assert use_case.execute(PostSubmission("1", "sub", "t", "   ", "/p")).status == "skipped_empty"
    scorer.inspect.return_value = None
    assert use_case.execute(SAMPLE_POST).status == "skipped_too_short"
    notifier.notify.assert_not_called()


def test_http_ai_sniper_client() -> None:
    http = MagicMock()
    http.post.return_value = _FakeResponse(
        200,
        {"ai_likelihood": 74.5, "estimated_ai_share": 61.2, "verdict": "likely"},
    )
    client = HttpAiSniperClient(
        endpoint_url="https://example.gateway.dev/ensemble/inspect",
        api_key="key123",
        http_client=http,
    )
    score = client.inspect("hello")
    assert score == InspectionScore(74.5, 61.2, "likely")
    http.post.assert_called_once()
    assert http.post.call_args.kwargs["headers"]["x-api-key"] == "key123"

    http.post.return_value = _FakeResponse(422, {"detail": "too short"}, "too short")
    assert client.inspect("hi") is None

    http.post.return_value = _FakeResponse(503, None, "unavailable")
    with pytest.raises(RuntimeError, match="HTTP 503"):
        client.inspect("hello")


def test_praw_and_webhook_notifiers() -> None:
    score = InspectionScore(80.0, 50.0, "likely")
    decision = AlertDecision(True, 50.0, ("overall_likelihood", "estimated_ai_share"))

    reddit = MagicMock()
    modmail = PrawModmailNotifier(reddit)
    assert modmail.notify(SAMPLE_POST, score, decision) == "modmail:r/testsub"
    reddit.subreddit.assert_called_once_with("testsub")
    reddit.subreddit.return_value.message.assert_called_once()

    http = MagicMock()
    http.post.return_value = _FakeResponse(204)
    discord = DiscordWebhookNotifier("https://discord.com/api/webhooks/1/tok", http_client=http)
    assert discord.notify(SAMPLE_POST, score, decision) == "discord:204"

    http.post.return_value = _FakeResponse(200)
    slack = SlackWebhookNotifier("https://hooks.slack.com/services/a/b/c", http_client=http)
    assert slack.notify(SAMPLE_POST, score, decision) == "slack:200"
