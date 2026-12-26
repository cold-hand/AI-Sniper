"""No-OAuth AI-Sniper Reddit poller entry point (polls /r/<sub>/new.json -> Discord/Slack/Console)."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv

from bot.application.ports import AlertNotifierPort
from bot.application.scan_post_use_case import ScanPostUseCase
from bot.domain.policy import DEFAULT_ALERT_THRESHOLD
from bot.infrastructure.ai_sniper_client import HttpAiSniperClient
from bot.infrastructure.notifiers import (
    ConsoleNotifier,
    DiscordWebhookNotifier,
    SlackWebhookNotifier,
)
from bot.infrastructure.reddit_public_poller import RedditPublicFeedPoller

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_sniper_poller")


@dataclass(frozen=True)
class PollerConfig:
    subreddits: str
    user_agent: str
    ai_sniper_endpoint: str
    ai_sniper_api_key: str
    threshold: float
    poll_interval_s: float
    discord_webhook_url: str
    slack_webhook_url: str

    @classmethod
    def from_env(cls) -> PollerConfig:
        load_dotenv("bot/.env")
        load_dotenv()

        subreddits = os.getenv("SUBREDDITS", "").strip()
        if not subreddits:
            raise RuntimeError("Missing required environment variable: SUBREDDITS")

        raw_threshold = os.getenv("AI_SNIPER_THRESHOLD", str(DEFAULT_ALERT_THRESHOLD)).strip()
        raw_interval = os.getenv("POLL_INTERVAL_S", "30").strip()

        return cls(
            subreddits=subreddits,
            user_agent=os.getenv(
                "REDDIT_USER_AGENT", "windows:ai-sniper-poller:v0.1 (private subreddit monitor)"
            ).strip(),
            ai_sniper_endpoint=os.getenv(
                "AI_SNIPER_ENDPOINT", "http://127.0.0.1:8755/ensemble/inspect"
            ).strip(),
            ai_sniper_api_key=os.getenv("AI_SNIPER_API_KEY", "").strip(),
            threshold=float(raw_threshold) if raw_threshold else DEFAULT_ALERT_THRESHOLD,
            poll_interval_s=max(10.0, float(raw_interval) if raw_interval else 30.0),
            discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
            slack_webhook_url=os.getenv("SLACK_WEBHOOK_URL", "").strip(),
        )


def run() -> None:
    cfg = PollerConfig.from_env()
    notifiers: list[AlertNotifierPort] = []
    if cfg.discord_webhook_url:
        notifiers.append(DiscordWebhookNotifier(cfg.discord_webhook_url))
    if cfg.slack_webhook_url:
        notifiers.append(SlackWebhookNotifier(cfg.slack_webhook_url))
    if not notifiers:
        logger.info("No Discord/Slack webhook configured; printing flagged alerts to console.")
        notifiers.append(ConsoleNotifier())

    poller = RedditPublicFeedPoller(subreddits=cfg.subreddits, user_agent=cfg.user_agent)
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
        "AI-Sniper no-OAuth poller started for r/%s (every %.0fs, endpoint=%s, threshold=%.1f%%)",
        cfg.subreddits,
        cfg.poll_interval_s,
        cfg.ai_sniper_endpoint,
        cfg.threshold,
    )

    while True:
        try:
            new_posts = poller.poll()
            for post in new_posts:
                logger.info("New post detected: %s (%s)", post.id, post.title[:60])
                try:
                    use_case.execute(post)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to scan post %s", post.id)
        except Exception:  # noqa: BLE001
            logger.exception("Polling cycle failed; retrying in %.0fs...", cfg.poll_interval_s)
        time.sleep(cfg.poll_interval_s)


if __name__ == "__main__":
    run()
