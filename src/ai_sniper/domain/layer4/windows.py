"""Windowed document decomposition for layer 4 (pure domain, no I/O).

Reddit-aware sentence splitting plus word-based overlapping windows that always
start and end on sentence boundaries. Window scores map back to sentences with
a word-count-weighted average over the windows that fully cover each sentence,
and the document's ``estimated_ai_share`` is the word-weighted share of
sentences whose calibrated probability clears a threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_WINDOW_WORDS = 120
DEFAULT_STRIDE_WORDS = 60

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_BULLET = re.compile(r"^(?:[-*+•‣··]\s+|\d{1,3}[.)]\s+)")
_EMOJI_OK = re.compile(r"^[\s\W]+$")  # only non-word chars (pure emoji/punct)


@dataclass(frozen=True)
class Sentence:
    text: str
    words: int


@dataclass(frozen=True)
class Window:
    start: int  # inclusive sentence index
    end: int  # exclusive sentence index
    text: str
    words: int


@dataclass(frozen=True)
class WindowedDocument:
    sentences: tuple[Sentence, ...]
    windows: tuple[Window, ...]


def _is_bullet(line: str) -> bool:
    return bool(_BULLET.match(line))


def _has_sentence_punctuation(line: str) -> bool:
    return any(ch in ".!?…" for ch in line)


def split_sentences(text: str) -> tuple[Sentence, ...]:
    """Split Reddit text into sentences: punctuation AND newline boundaries.

    Bullet/list lines and lines without sentence punctuation stay whole;
    empty lines are ignored; emoji survive (text is never filtered).
    """
    sentences: list[Sentence] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if _is_bullet(line) or not _has_sentence_punctuation(line):
            pieces = [line]
        else:
            pieces = [piece.strip() for piece in _SENTENCE_SPLIT.split(line) if piece.strip()]
        # fragment pieces with no word character at all (trailing emojis/symbols)
        # belong to the previous sentence rather than standing alone
        merged: list[str] = []
        for piece in pieces:
            if merged and not any(ch.isalnum() for ch in piece):
                merged[-1] = f"{merged[-1]} {piece}".strip()
            else:
                merged.append(piece)
        for piece in merged:
            sentences.append(Sentence(text=piece, words=len(piece.split())))
    return tuple(sentences)


def build_windows(
    sentences: tuple[Sentence, ...] | list[Sentence],
    *,
    window_words: int = DEFAULT_WINDOW_WORDS,
    stride_words: int = DEFAULT_STRIDE_WORDS,
) -> tuple[Window, ...]:
    """Word-based overlapping windows that end on sentence boundaries.

    Documents shorter than ``window_words`` produce a single whole-text window.
    A sentence longer than ``window_words`` becomes a window by itself rather
    than blocking progress. Starts always fall on sentence boundaries too.
    """
    if window_words < 1:
        raise ValueError("window_words must be at least 1")
    if not 1 <= stride_words <= window_words:
        raise ValueError("stride_words must be within [1, window_words]")
    total = sum(sentence.words for sentence in sentences)
    if not total:
        raise ValueError("document must contain at least one non-empty sentence")
    if total <= window_words:
        return (Window(start=0, end=len(sentences), text=_join(sentences, 0, len(sentences)), words=total),)

    windows: list[Window] = []
    start = 0
    while start < len(sentences):
        end = start
        count = 0
        while end < len(sentences):
            count += sentences[end].words
            end += 1
            if count >= window_words:
                break
        windows.append(Window(start=start, end=end, text=_join(sentences, start, end), words=count))
        if end >= len(sentences):
            break
        removed = 0
        while removed < stride_words and start < end:
            removed += sentences[start].words
            start += 1
        # start may land exactly on `end` - harmless: the next window still
        # begins at a sentence boundary and adds at least one sentence.
    return tuple(windows)


def _join(sentences: tuple[Sentence, ...] | list[Sentence], start: int, end: int) -> str:
    return " ".join(sentence.text for sentence in sentences[start:end])


def windows_covering(windowed: WindowedDocument, sentence_index: int) -> list[Window]:
    return [
        window
        for window in windowed.windows
        if window.start <= sentence_index < window.end
    ]


def sentence_values(windowed: WindowedDocument, window_values: list[float]) -> list[float]:
    """Word-count-weighted per-sentence average over fully covering windows.

    Windows start and end on sentence boundaries, so every covering window
    contains the whole sentence; the over-lap weight is the sentence's own word
    count for each covering window, which reduces to their arithmetic mean.
    """
    if len(window_values) != len(windowed.windows):
        raise ValueError(
            f"one value per window required (got {len(window_values)} values for {len(windowed.windows)} windows)"
        )
    values = []
    for index in range(len(windowed.sentences)):
        covered = [
            window_values[window_index]
            for window_index, window in enumerate(windowed.windows)
            if window.start <= index < window.end
        ]
        if not covered:
            raise ValueError(f"sentence {index} is not covered by any window")
        values.append(sum(covered) / len(covered))
    return values


def share_above_threshold(
    sentences: tuple[Sentence, ...] | list[Sentence],
    probabilities: list[float],
    *,
    threshold: float = 0.5,
) -> float:
    """Word-weighted share of sentences whose probability clears the threshold."""
    if len(probabilities) != len(sentences):
        raise ValueError("one probability per sentence required")
    total = sum(sentence.words for sentence in sentences)
    if not total:
        raise ValueError("document must contain at least one non-empty sentence")
    flagged = sum(
        sentence.words
        for sentence, probability in zip(sentences, probabilities)
        if probability >= threshold
    )
    return 100.0 * flagged / total
