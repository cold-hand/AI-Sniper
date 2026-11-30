"""Leakage checks: exact normalized-text hashes and 12-word shingles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

SHINGLE_WORDS = 12


class LeakageError(RuntimeError):
    """Raised when held-out text collides with calibration/comparison data."""


def normalize_text(text: str) -> str:
    """Lowercase and collapse all whitespace (the spec's normalization)."""
    return " ".join(text.split()).lower()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def shingle_hashes(text: str, n: int = SHINGLE_WORDS) -> set[str]:
    """md5 of every n-word sliding shingle of the normalized text."""
    words = normalize_text(text).split(" ")
    if len(words) < n:
        return set()
    return {
        hashlib.md5(" ".join(words[i : i + n]).encode("utf-8")).hexdigest()
        for i in range(len(words) - n + 1)
    }


@dataclass
class ForbiddenIndex:
    text_hashes: set[str] = field(default_factory=set)
    shingle_hashes: set[str] = field(default_factory=set)

    def add(self, text: str) -> None:
        self.text_hashes.add(text_hash(text))
        self.shingle_hashes |= shingle_hashes(text)


def _collect_strings(node: object, min_length: int) -> Iterator[str]:
    """Yield any string value in parsed JSON that could be a document."""
    if isinstance(node, str):
        if len(node) >= min_length:
            yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _collect_strings(value, min_length)
    elif isinstance(node, list):
        for value in node:
            yield from _collect_strings(value, min_length)


def read_jsonish(path: Path) -> Iterator[object]:
    """Yield rows from a .jsonl file, a whole-file .json array, or a mixed bag.

    Unparseable lines are skipped with a warning (count reported once per
    file) instead of aborting the whole gate; a skipped line can never
    contribute its shingles, which the caller sees in the warning.
    """
    raw = path.read_text(encoding="utf-8-sig")
    stripped = raw.lstrip()
    if path.suffix == ".json" and stripped.startswith("["):
        yield from json.loads(raw)
        return
    skipped = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
    if skipped:
        print(f"leakage: warning: skipped {skipped} unparseable line(s) in {path.name}")


def build_forbidden_index(paths: Iterable[Path], min_length: int = 100) -> ForbiddenIndex:
    """Hash every string (>= min_length) found anywhere in the given files."""
    index = ForbiddenIndex()
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        for row in read_jsonish(path):
            for text in _collect_strings(row, min_length):
                index.add(text)
    return index


@dataclass
class LeakageHit:
    sample_id: str
    reason: str


def assert_no_leakage(samples: Iterable[dict], index: ForbiddenIndex) -> list[LeakageHit]:
    """Raise LeakageError if any sample's text or 12-word shingles hit the index."""
    hits: list[LeakageHit] = []
    for sample in samples:
        sample_id = str(sample.get("id", "?"))
        text = str(sample.get("text", ""))
        if text and text_hash(text) in index.text_hashes:
            hits.append(LeakageHit(sample_id, "exact-normalized-hash"))
        elif text:
            overlap = shingle_hashes(text) & index.shingle_hashes
            if overlap:
                hits.append(LeakageHit(sample_id, f"12-word-shingle ({len(overlap)} shingles)"))
    if hits:
        summary = "; ".join(f"{hit.sample_id}: {hit.reason}" for hit in hits[:10])
        raise LeakageError(f"{len(hits)} held-out sample(s) collide with calibration data: {summary}")
    return []
