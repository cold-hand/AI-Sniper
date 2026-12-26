"""Unit tests for the no-OAuth RedditPublicFeedPoller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest

from bot.infrastructure.reddit_public_poller import RedditPublicFeedPoller


@dataclass
class _FakeGetResponse:
    status_code: int
    payload: Any = None
    text: str = ""

    def json(self) -> Any:
        return self.payload


def _make_listing(posts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"data": {"children": [{"kind": "t3", "data": p} for p in posts]}}


def test_poller_seeds_on_first_call_then_emits_only_new_posts_chronologically() -> None:
    http = MagicMock()
    http.get.side_effect = [
        _FakeGetResponse(
            200,
            _make_listing(
                [
                    {
                        "id": "old2",
                        "subreddit": "testsub",
                        "title": "Old 2",
                        "selftext": "Old body 2",
                        "permalink": "/r/testsub/comments/old2/",
                        "author": "alice",
                    },
                    {
                        "id": "old1",
                        "subreddit": "testsub",
                        "title": "Old 1",
                        "selftext": "Old body 1",
                        "permalink": "/r/testsub/comments/old1/",
                        "author": "bob",
                    },
                ]
            ),
        ),
        _FakeGetResponse(
            200,
            _make_listing(
                [
                    {
                        "id": "new2",
                        "subreddit": "testsub",
                        "title": "New 2",
                        "selftext": "New body 2",
                        "permalink": "/r/testsub/comments/new2/",
                        "author": "dave",
                    },
                    {
                        "id": "new1",
                        "subreddit": "testsub",
                        "title": "New 1",
                        "selftext": "New body 1",
                        "permalink": "/r/testsub/comments/new1/",
                        "author": "carol",
                    },
                    {
                        "id": "old2",
                        "subreddit": "testsub",
                        "title": "Old 2",
                        "selftext": "Old body 2",
                        "permalink": "/r/testsub/comments/old2/",
                        "author": "alice",
                    },
                ]
            ),
        ),
    ]

    poller = RedditPublicFeedPoller("testsub", http_client=http)

    # First poll seeds existing IDs and emits nothing.
    assert poller.poll() == []

    # Second poll emits only new1 then new2 (chronological order).
    second = poller.poll()
    assert [p.id for p in second] == ["new1", "new2"]
    assert second[0].author_name == "carol"
    assert second[1].title == "New 2"


def test_poller_handles_rate_limit_and_errors() -> None:
    http = MagicMock()
    http.get.return_value = _FakeGetResponse(429, None, "rate limited")
    poller = RedditPublicFeedPoller("testsub", http_client=http)
    assert poller.poll() == []

    http.get.return_value = _FakeGetResponse(503, None, "service unavailable")
    with pytest.raises(RuntimeError, match="HTTP 503"):
        poller.poll()
