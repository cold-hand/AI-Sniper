"""Composition root for the AI-Sniper PRAW moderator bot."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv

from bot.application.ports import AlertNotifierPort
from bot.application.scan_post_use_case import ScanPostUseCase
from bot.domain.models import PostSubmission
from bot.domain.policy import DEFAULT_ALERT_THRESHOLD
from bot.infrastructure.ai_sniper_client import HttpAiSniperClient
from bot.infrastructure.notifiers import (
    DiscordWebhookNotifier,
    PrawModmailNotifier,
    SlackWebhookNotifier,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_sniper_bot")


@dataclass(frozen=True)
class BotConfig:
    reddit_client_id: str
    reddit_client_secret: str
    reddit_username: str
    reddit_password: str
    reddit_user_agent: str
    subreddits: str
    ai_sniper_endpoint: str
    ai_sniper_api_key: str
    threshold: float
    enable_modmail: bool
    discord_webhook_url: str
    slack_webhook_url: str

    @classmethod
    def from_env(cls) -> BotConfig:
        load_dotenv("bot/.env")
        load_dotenv()

        def req(key: str) -> str:
            val = os.getenv(key, "").strip()
            if not val:
                raise RuntimeError(f"Missing required environment variable: {key}")
            return val

        raw_threshold = os.getenv("AI_SNIPER_THRESHOLD", str(DEFAULT_ALERT_THRESHOLD)).strip()
        threshold = float(raw_threshold) if raw_threshold else DEFAULT_ALERT_THRESHOLD
        enable_modmail = os.getenv("ENABLE_MODMAIL", "true").strip().lower() in ("1", "true", "yes")

        return cls(
            reddit_client_id=req("REDDIT_CLIENT_ID"),
            reddit_client_secret=req("REDDIT_CLIENT_SECRET"),
            reddit_username=req("REDDIT_USERNAME"),
            reddit_password=req("REDDIT_PASSWORD"),
            reddit_user_agent=os.getenv("REDDIT_USER_AGENT", "ai-sniper-bot/0.1 (private mod bot)"),
            subreddits=req("SUBREDDITS"),
            ai_sniper_endpoint=os.getenv(
                "AI_SNIPER_ENDPOINT", "http://127.0.0.1:8755/ensemble/inspect"
            ).strip(),
            ai_sniper_api_key=os.getenv("AI_SNIPER_API_KEY", "").strip(),
            threshold=threshold,
            enable_modmail=enable_modmail,
            discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
            slack_webhook_url=os.getenv("SLACK_WEBHOOK_URL", "").strip(),
        )


def run() -> None:
    import praw  # imported at runtime so domain/app/infra unit tests don't require praw installed

    cfg = BotConfig.from_env()
    reddit = praw.Reddit(
        client_id=cfg.reddit_client_id,
        client_secret=cfg.reddit_client_secret,
        username=cfg.reddit_username,
        password=cfg.reddit_password,
        user_agent=cfg.reddit_user_agent,
    )

    notifiers: list[AlertNotifierPort] = []
    if cfg.enable_modmail:
        notifiers.append(PrawModmailNotifier(reddit))
    if cfg.discord_webhook_url:
        notifiers.append(DiscordWebhookNotifier(cfg.discord_webhook_url))
    if cfg.slack_webhook_url:
        notifiers.append(SlackWebhookNotifier(cfg.slack_webhook_url))

    if not notifiers:
        raise RuntimeError("Enable at least one alert channel (ENABLE_MODMAIL, DISCORD_WEBHOOK_URL, or SLACK_WEBHOOK_URL).")

    scoring_client = HttpAiSniperClient(
        endpoint_url=cfg.ai_sniper_endpoint,
        api_key=cfg.ai_sniper_api_key,
    )
    use_case = ScanPostUseCase(
        scoring_client=scoring_client,
        notifiers=notifiers,
        threshold=cfg.threshold,
    )

    logger.info(
        "AI-Sniper PRAW bot started for r/%s (endpoint=%s, threshold=%.1f%%, channels=%s)",
        cfg.subreddits,
        cfg.ai_sniper_endpoint,
        cfg.threshold,
        [n.channel for n in notifiers],
    )

    while True:
        try:
            subreddit = reddit.subreddit(cfg.subreddits)
            for submission in subreddit.stream.submissions(skip_existing=True):
                post = PostSubmission(
                    id=submission.id,
                    subreddit_name=str(submission.subreddit.display_name),
                    title=submission.title or "",
                    body=submission.selftext or "",
                    permalink=submission.permalink or "",
                    author_name=submission.author.name if submission.author else None,
                )
                try:
                    use_case.execute(post)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to scan post %s", post.id)
        except Exception:  # noqa: BLE001
            logger.exception("Reddit stream interrupted; reconnecting in 10s...")
            time.sleep(10)


if __name__ == "__main__":
    run()
