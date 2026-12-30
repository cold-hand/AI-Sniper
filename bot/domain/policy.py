"""Pure domain policy and alert formatters for the AI-Sniper PRAW bot."""

from __future__ import annotations

import math
from typing import Any

from bot.domain.models import (
    AlertDecision,
    AlertReason,
    InspectionScore,
    ModmailAlert,
    PostSubmission,
)

DEFAULT_ALERT_THRESHOLD = 70.0
MAX_TEXT_LENGTH = 40_000
REDDIT_ORIGIN = "https://www.reddit.com"
MAX_MODMAIL_SUBJECT_LENGTH = 100
ALERT_EMBED_COLOR = 0xF43F5E


def extract_scannable_text(raw_body: str | None) -> str | None:
    if not raw_body:
        return None
    trimmed = raw_body.strip()
    if not trimmed:
        return None
    return trimmed[:MAX_TEXT_LENGTH] if len(trimmed) > MAX_TEXT_LENGTH else trimmed


def evaluate_score(
    score: InspectionScore,
    threshold: float = DEFAULT_ALERT_THRESHOLD,
) -> AlertDecision:
    effective = threshold if math.isfinite(threshold) and 1.0 <= threshold <= 100.0 else DEFAULT_ALERT_THRESHOLD
    reasons: list[AlertReason] = []
    if math.isfinite(score.ai_likelihood) and score.ai_likelihood >= effective:
        reasons.append("overall_likelihood")
    if (
        score.estimated_ai_share is not None
        and math.isfinite(score.estimated_ai_share)
        and score.estimated_ai_share >= effective
    ):
        reasons.append("estimated_ai_share")
    return AlertDecision(
        should_alert=len(reasons) > 0,
        threshold=effective,
        reasons=tuple(reasons),
    )


def build_post_url(permalink: str) -> str:
    trimmed = permalink.strip()
    if trimmed.lower().startswith(("http://", "https://")):
        return trimmed
    path = trimmed if trimmed.startswith("/") else f"/{trimmed}"
    return f"{REDDIT_ORIGIN}{path}"


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def format_modmail_alert(
    post: PostSubmission,
    score: InspectionScore,
    decision: AlertDecision,
) -> ModmailAlert:
    peak = (
        max(score.ai_likelihood, score.estimated_ai_share)
        if score.estimated_ai_share is not None
        else score.ai_likelihood
    )
    raw_subject = f"AI-Sniper Alert: Post likely AI-generated ({_fmt_pct(peak)})"
    subject = raw_subject[:MAX_MODMAIL_SUBJECT_LENGTH]
    post_url = build_post_url(post.permalink)
    share_str = _fmt_pct(score.estimated_ai_share) if score.estimated_ai_share is not None else "N/A"

    lines = [
        f"A new post in **r/{post.subreddit_name}** was scanned by **AI-Sniper** and is **likely to be AI generated** (crossed the {_fmt_pct(decision.threshold)} alert threshold).",
        "",
        f"**Post:** {post.title or '(untitled)'}",
        f"**URL:** {post_url}",
    ]
    if post.author_name:
        lines.append(f"**Author:** u/{post.author_name}")
    lines.extend(
        [
            "",
            "### AI-Sniper Scores",
            f"- **Overall AI Likelihood:** {_fmt_pct(score.ai_likelihood)}",
            f"- **Estimated AI Share:** {share_str}",
            f"- **Verdict:** {score.verdict}",
        ]
    )
    return ModmailAlert(subject=subject, body_markdown="\n".join(lines))


def format_discord_payload(
    post: PostSubmission,
    score: InspectionScore,
    decision: AlertDecision,
) -> dict[str, Any]:
    post_url = build_post_url(post.permalink)
    share_str = _fmt_pct(score.estimated_ai_share) if score.estimated_ai_share is not None else "N/A"
    fields = [
        {"name": "Overall AI Likelihood", "value": _fmt_pct(score.ai_likelihood), "inline": True},
        {"name": "Estimated AI Share", "value": share_str, "inline": True},
        {"name": "Verdict", "value": score.verdict, "inline": True},
    ]
    if post.author_name:
        fields.append({"name": "Author", "value": f"u/{post.author_name}", "inline": True})
    return {
        "content": f"AI-Sniper flagged a post in **r/{post.subreddit_name}** as likely to be AI generated.",
        "embeds": [
            {
                "title": post.title or "(untitled)",
                "url": post_url,
                "description": (
                    f"This post is **likely to be AI generated** "
                    f"(crossed the {_fmt_pct(decision.threshold)} alert threshold).\n{post_url}"
                ),
                "color": ALERT_EMBED_COLOR,
                "fields": fields,
            }
        ],
    }


def format_slack_payload(
    post: PostSubmission,
    score: InspectionScore,
    decision: AlertDecision,
) -> dict[str, Any]:
    post_url = build_post_url(post.permalink)
    share_str = _fmt_pct(score.estimated_ai_share) if score.estimated_ai_share is not None else "N/A"
    author_suffix = f" by u/{post.author_name}" if post.author_name else ""
    fallback = (
        f'AI-Sniper Alert (r/{post.subreddit_name}): "{post.title or "(untitled)"}"{author_suffix} '
        f"is likely to be AI generated (Overall: {_fmt_pct(score.ai_likelihood)}, "
        f"Estimated AI Share: {share_str}). {post_url}"
    )
    fields = [
        {"type": "mrkdwn", "text": f"*Overall AI Likelihood:*\n{_fmt_pct(score.ai_likelihood)}"},
        {"type": "mrkdwn", "text": f"*Estimated AI Share:*\n{share_str}"},
        {"type": "mrkdwn", "text": f"*Verdict:*\n{score.verdict}"},
    ]
    if post.author_name:
        fields.append({"type": "mrkdwn", "text": f"*Author:*\nu/{post.author_name}"})
    return {
        "text": fallback,
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "AI-Sniper Alert: Likely AI-Generated Post"},
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"A new post in *r/{post.subreddit_name}* is *likely to be AI generated* "
                        f"(crossed the {_fmt_pct(decision.threshold)} threshold).\n"
                        f"*Post:* <{post_url}|{post.title or '(untitled)'}>\n*URL:* {post_url}"
                    ),
                },
            },
            {"type": "section", "fields": fields},
        ],
    }
