"""Bucket and rejection-filter tests for the held-out sampling."""

import pytest

from src.ai_sniper.evaluation.corpus_filters import (
    is_link_only,
    length_bucket,
    looks_rejectable,
    quote_line_ratio,
    word_count,
)


def test_word_count_and_buckets() -> None:
    assert word_count("one two three") == 3
    assert length_bucket(24) == "under-100"
    assert length_bucket(99) == "under-100"
    assert length_bucket(100) == "100-300"
    assert length_bucket(300) == "100-300"
    assert length_bucket(301) == "over-300"


def test_link_only_detection() -> None:
    assert is_link_only("check this https://example.com http://x.org and www.foo.bar")
    assert not is_link_only(
        "Yesterday I finally fixed the porch light after a whole week, "
        "and here is the guide I used https://example.com/guide for anyone curious."
    )


def test_quote_ratio() -> None:
    text = "not a quote\n> quoted line\n> another quote\nplain line here"
    assert pytest.approx(0.5) == quote_line_ratio(text)


def test_rejections() -> None:
    assert looks_rejectable("code:\n```python\nx=1\n```") == "contains-code"
    assert looks_rejectable("> quote\n> quote\n> quote\n> quote\nplain") == "mostly-quotes"
    assert looks_rejectable("https://a.com http://b.com www.c.com") == "link-only"
    assert looks_rejectable("A perfectly normal sentence about gardening.") is None
