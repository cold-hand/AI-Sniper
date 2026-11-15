"""Tests for the leakage (exact-hash + 12-word shingle) checks."""

import json
from pathlib import Path

import pytest

from src.ai_sniper.evaluation.leakage import (
    LeakageError,
    assert_no_leakage,
    build_forbidden_index,
    normalize_text,
    shingle_hashes,
    text_hash,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_normalization_is_lowercase_collapsed() -> None:
    assert normalize_text("  Hello\n WoRLD \tagain ") == "hello world again"


def test_shingles_need_twelve_words() -> None:
    assert shingle_hashes("short text") == set()
    long_text = " ".join(f"w{i}" for i in range(20))
    assert len(shingle_hashes(long_text)) == 20 - 12 + 1


def test_exact_duplicate_is_caught(tmp_path: Path) -> None:
    source = (
        "A perfectly ordinary story about a lost umbrella, the crowded bus it fell under, "
        "and the tired commuter who eventually found it again near the depot."
    )
    forbidden = build_forbidden_index([_write_jsonl(tmp_path / "cal.jsonl", [{"text": source, "label": 0}])])
    assert forbidden.text_hashes, "index should hash the calibration row"
    with pytest.raises(LeakageError, match="exact-normalized-hash"):
        assert_no_leakage([{"id": "h-1", "text": source}], forbidden)


def test_shared_twelve_word_span_is_caught(tmp_path: Path) -> None:
    span = "the weather station downtown reported twelve unexpected inches of heavy overnight snowfall"
    source = f"Intro sentence that differs completely from the candidate text here. {span} and then it melted."
    candidate = f"Different opening here entirely with new words about breakfast. {span} by noon the roads were clear."
    forbidden = build_forbidden_index([_write_jsonl(tmp_path / "cal.jsonl", [{"text": source}])])
    with pytest.raises(LeakageError, match="12-word-shingle"):
        assert_no_leakage([{"id": "h-2", "text": candidate}], forbidden)


def test_paraphrase_passes_and_strings_nested_deep_are_found(tmp_path: Path) -> None:
    source = (
        "A story with completely different vocabulary, characters and pacing than any "
        "candidate text will ever plausibly reuse in its written form this morning."
    )
    rows = [{"nested": {"deep": {"text": source}}}]

    path = tmp_path / "cal.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    forbidden = build_forbidden_index([path])

    assert_no_leakage([{"id": "h-3", "text": "Entirely fresh prose about kites, thunderstorms and Saturday breakfast routines shared over jam."}], forbidden)
    assert text_hash(source) in forbidden.text_hashes


def test_missing_file_is_skipped(tmp_path: Path) -> None:
    assert build_forbidden_index([tmp_path / "nope.jsonl"]).text_hashes == set()
