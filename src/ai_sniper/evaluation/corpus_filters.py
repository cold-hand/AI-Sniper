"""Pure Reddit-corpus filters used by the held-out sampling (no I/O)."""

from __future__ import annotations

import re

LENGTH_BUCKETS: tuple[str, ...] = ("under-100", "100-300", "over-300")

_CODE_FENCE = re.compile(r"```|~~~|\bdef \w+\(|\bimport \w+\b")
_QUOTE_LINE = re.compile(r"^\s{0,4}>", re.MULTILINE)
_URL_TOKEN = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"\[[^\]]{1,80}\]\((?:https?://|/u?/)\S{1,200}" r"\)")


def word_count(text: str) -> int:
    return len(text.split())


def length_bucket(words: int) -> str:
    """Word-count bucket: under 100 / 100-300 / over 300 (as specified)."""
    if words < 100:
        return LENGTH_BUCKETS[0]
    if words <= 300:
        return LENGTH_BUCKETS[1]
    return LENGTH_BUCKETS[2]


def is_link_only(text: str) -> bool:
    """Mostly-link post: URL tokens rival prose tokens."""
    words = [word for word in text.split() if not _URL_TOKEN.fullmatch(word)]
    urls = len(_URL_TOKEN.findall(text))
    return urls >= 1 and len(words) < 4 * urls


def quote_line_ratio(text: str) -> float:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    quoted = sum(1 for line in lines if _QUOTE_LINE.match(line))
    return quoted / len(lines)


def looks_rejectable(text: str) -> str | None:
    """Return a rejection reason (or None if the post is usable as prose)."""
    if _CODE_FENCE.search(text):
        return "contains-code"
    if quote_line_ratio(text) > 0.25:
        return "mostly-quotes"
    if is_link_only(text):
        return "link-only"
    return None
