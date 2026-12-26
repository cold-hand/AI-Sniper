"""No-OAuth Reddit public JSON feed poller (uses /r/<sub>/new.json)."""

from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx

from bot.domain.models import PostSubmission

logger = logging.getLogger(__name__)


class HttpGetResponseLike(Protocol):
    status_code: int
    text: str

    def json(self) -> Any: ...


class HttpGetClientLike(Protocol):
    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpGetResponseLike: ...


class RedditPublicFeedPoller:
    """Polls Reddit's public /r/<subreddits>/new.json feed without OAuth credentials."""

    def __init__(
        self,
        subreddits: str,
        user_agent: str = "windows:ai-sniper-poller:v0.1 (private mod tool)",
        limit: int = 25,
        timeout_s: float = 15.0,
        http_client: HttpGetClientLike | None = None,
    ) -> None:
        cleaned = subreddits.strip().lstrip("r/")
        if not cleaned:
            raise ValueError("RedditPublicFeedPoller requires a non-empty subreddits value")
        self._url = f"https://old.reddit.com/r/{cleaned}/new.json?limit={limit}"
        self._user_agent = user_agent
        self._timeout_s = timeout_s
        self._http = http_client or httpx.Client(follow_redirects=True)
        self._seen_ids: set[str] = set()
        self._seeded = False

    def poll(self) -> list[PostSubmission]:
        """Fetch latest posts. First call seeds seen IDs and returns []; later calls return new posts oldest-first."""
        response = self._http.get(
            self._url,
            headers={
                "User-Agent": self._user_agent,
                "Accept": "application/json",
            },
            timeout=self._timeout_s,
        )

        if response.status_code == 429:
            logger.warning("Reddit rate-limited (HTTP 429); will retry on next interval.")
            return []
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(
                f"Reddit public feed request failed with HTTP {response.status_code}: {response.text[:200]}"
            )

        payload = response.json()
        children = payload.get("data", {}).get("children", []) if isinstance(payload, dict) else []
        posts = [self._parse_child(child) for child in children]
        valid_posts = [p for p in posts if p is not None]

        if not self._seeded:
            for post in valid_posts:
                self._seen_ids.add(post.id)
            self._seeded = True
            logger.info("Seeded %d existing post(s); now watching for new submissions.", len(self._seen_ids))
            return []

        new_posts: list[PostSubmission] = []
        # Reddit returns newest-first; iterate reversed so we emit chronologically (oldest-first).
        for post in reversed(valid_posts):
            if post.id not in self._seen_ids:
                self._seen_ids.add(post.id)
                new_posts.append(post)
        return new_posts

    @staticmethod
    def _parse_child(child: Any) -> PostSubmission | None:
        if not isinstance(child, dict):
            return None
        data = child.get("data")
        if not isinstance(data, dict):
            return None
        post_id = str(data.get("id", "")).strip()
        subreddit = str(data.get("subreddit", "")).strip()
        if not post_id or not subreddit:
            return None
        author = data.get("author")
        author_name = str(author) if isinstance(author, str) and author and author != "[deleted]" else None
        return PostSubmission(
            id=post_id,
            subreddit_name=subreddit,
            title=str(data.get("title", "") or ""),
            body=str(data.get("selftext", "") or ""),
            permalink=str(data.get("permalink", "") or ""),
            author_name=author_name,
        )
