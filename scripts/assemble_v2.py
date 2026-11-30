"""Assemble the v2 corpora.

Outputs (all under data/calibration_v2/):
  train_mix.jsonl          classic-ensemble input: old calibration + fresh v2
                           train rows (humans, AI posts, polished) - labels 0/1
  calibration_layer4_v2.jsonl   segment/document fit input: old layer-4 rows + fresh train hybrids
  holdout_v2.jsonl         FROZEN-equivalent holdout: v2 holdout rows only (never fit on)
Prints a full accounting (counts per source, class balance, hashes of inputs).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data/calibration_v2"


def read_rows(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    old = read_rows(ROOT / "data/calibration.jsonl")
    old_l4 = read_rows(ROOT / "data/calibration_layer4.jsonl")
    humans = read_rows(V2 / "human_v2.jsonl")
    ai_rows: list[dict] = []
    for path in sorted(V2.glob("ai_v2_*.jsonl")):
        ai_rows.extend(read_rows(path))
    polished = read_rows(V2 / "polished_v2.jsonl")
    hybrids = read_rows(V2 / "hybrids_v2.jsonl")

    v2_train_humans = [r for r in humans if r["split"] == "train"]
    v2_holdout_humans = [r for r in humans if r["split"] == "holdout"]
    v2_train_ai = [r for r in ai_rows if r["split"] == "train"]
    v2_holdout_ai = [r for r in ai_rows if r["split"] == "holdout"]
    v2_train_polished = [r for r in polished if r["split"] == "train"]
    v2_holdout_polished = [r for r in polished if r["split"] == "holdout"]

    train_mix = (
        [{"text": r["text"], "label": int(r["label"]), "source": "calibration_v1"} for r in old]
        + [{"text": r["text"], "label": 0, "source": "v2-human"} for r in v2_train_humans]
        + [{"text": r["text"], "label": 1, "source": "v2-ai"} for r in v2_train_ai]
        + [{"text": r["text"], "label": 0, "source": "v2-polished"} for r in v2_train_polished]
    )

    layer4 = old_l4 + [
        {
            "id": h["id"],
            "text": h["text"],
            "label": h["label"],
            "subtype": "hybrid",
            "model": h.get("model", "v2-splice"),
            "source": "v2",
            "sentence_labels": h["sentence_labels"],
        }
        for h in hybrids
    ]

    holdout = (
        [{"id": r["id"], "label": 0, "category": "human", "split": "holdout", "subreddit": r.get("subreddit"), "bucket": r.get("bucket"), "text": r["text"]} for r in v2_holdout_humans]
        + [{"id": r["id"], "label": 1, "category": "ai", "split": "holdout", "model": r.get("model"), "bucket": r.get("bucket"), "text": r["text"]} for r in v2_holdout_ai]
        + [{"id": r["id"], "label": 0, "category": f"polished-{r['strength']}", "split": "holdout", "bucket": r.get("bucket"), "text": r["text"]} for r in v2_holdout_polished]
    )

    (V2 / "train_mix.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_mix), encoding="utf-8")
    (V2 / "calibration_layer4_v2.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in layer4), encoding="utf-8")
    (V2 / "holdout_v2.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in holdout), encoding="utf-8")

    print(f"train_mix.jsonl: {len(train_mix)} rows")
    print(f"  old calibration: {len(old)}, v2 humans: {len(v2_train_humans)}, v2 AI: {len(v2_train_ai)}, v2 polished: {len(v2_train_polished)}")
    zeros = sum(1 for r in train_mix if r["label"] == 0)
    print(f"  class balance: {zeros} human / {len(train_mix) - zeros} ai")
    print(f"calibration_layer4_v2.jsonl: {len(layer4)} rows (old {len(old_l4)} + hybrids {len(hybrids)})")
    print(f"holdout_v2.jsonl: {len(holdout)} rows ({len(v2_holdout_humans)} human / {len(v2_holdout_ai)} ai / {len(v2_holdout_polished)} polished)")
    for name in ("train_mix.jsonl", "calibration_layer4_v2.jsonl", "holdout_v2.jsonl"):
        print(f"  {name} sha256 {sha256_file(V2 / name)}")


if __name__ == "__main__":
    main()
