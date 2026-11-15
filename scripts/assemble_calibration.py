"""Assemble data/calibration.jsonl from the corpus files + AI anchor samples.

Final composition (150 human / 150 ai):
  - human: data/corpus/human_pre2018.jsonl (150 verifiable pre-2018 samples)
  - ai:    the 7 verified AI anchors still in the old calibration set, plus
           data/corpus/ai_generated.jsonl (143 fresh multi-model samples)

Contaminated rows are dropped: any old sample labeled human but written by an
LLM (assistant-drafted chat texts) is excluded here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_PATH = ROOT / "data" / "calibration.jsonl"
HUMAN_PATH = ROOT / "data" / "corpus" / "human_pre2018.jsonl"
AI_PATH = ROOT / "data" / "corpus" / "ai_generated.jsonl"
OUT_PATH = ROOT / "data" / "calibration.jsonl"


def read_label_rows(path: Path, keep_label: int) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if row["label"] == keep_label:
                rows.append({"text": row["text"], "label": row["label"]})
    return rows


def main() -> int:
    anchors_ai = read_label_rows(OLD_PATH, keep_label=1)
    human = read_label_rows(HUMAN_PATH, keep_label=0)
    ai = read_label_rows(AI_PATH, keep_label=1)

    combined = anchors_ai + human + ai
    n_human = sum(1 for row in combined if row["label"] == 0)
    n_ai = sum(1 for row in combined if row["label"] == 1)

    tmp = OUT_PATH.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in combined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(OUT_PATH)

    print(f"anchors kept (ai): {len(anchors_ai)}")
    print(f"human added: {len(human)} | ai added: {len(ai)}")
    print(f"totals: {n_human} human / {n_ai} ai -> {OUT_PATH}")
    ok = n_human >= 150 and n_ai >= 150
    print("BALANCED" if ok else "SHORTFALL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
