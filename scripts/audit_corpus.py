"""Offline integrity audit of the calibration corpora before assembly."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THINK_RESIDUE = re.compile("atchet", re.IGNORECASE)


def audit(path: Path) -> None:
    texts: list[str] = []
    models: Counter[str] = Counter()
    bad: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            text = row["text"].strip()
            words = len(text.split())
            texts.append(text)
            if row.get("model"):
                models[row["model"]] += 1
            if words < 35:
                bad.append(f"line {index}: only {words} words")
            if THINK_RESIDUE.search(text) or row.get("thinking"):
                bad.append(f"line {index}: think residue")
    unique = len(set(texts))
    print(f"{path.name}: {len(texts)} rows, {unique} unique texts")
    if models:
        per_model = ", ".join(f"{m}={n}" for m, n in sorted(models.items()))
        print(f"  by model: {per_model}")
    if bad:
        print(f"  PROBLEMS ({len(bad)}):")
        for note in bad[:10]:
            print(f"    {note}")
    else:
        print("  clean")


def main() -> int:
    for name in ("human_pre2018.jsonl", "ai_generated.jsonl"):
        audit(ROOT / "data" / "corpus" / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
