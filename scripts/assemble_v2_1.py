"""Assemble the v2.1 evaluation holdout: v2 holdout (214) + 36 new polished + 36 hybrids = 286 rows.

Output: data/calibration_v2/holdout_v2_1.jsonl
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data/calibration_v2"


def load(name):
    return [json.loads(l) for l in (V2 / name).read_text(encoding="utf-8").splitlines() if l.strip()]


base = load("holdout_v2.jsonl")
polished = load("polished_v2b.jsonl")
hybrids = load("hybrids_holdout_v2.jsonl")

rows = list(base)
for r in polished:
    rows.append({
        "id": r["id"],
        "label": 0,
        "category": f"polished-{r['strength']}",
        "split": "holdout",
        "subreddit": r.get("subreddit"),
        "bucket": r.get("bucket"),
        "text": r["text"],
    })
for r in hybrids:
    rows.append({
        "id": r["id"],
        "label": int(r["doc_label"]),
        "label_hint": int(r["doc_label"]),
        "category": "hybrid",
        "kind": r["kind"],
        "sentence_units": r["sentence_units"],
        "sentence_labels": r["sentence_labels"],
        "doc_label": int(r["doc_label"]),
        "true_ai_word_share": r["true_ai_word_share"],
        "human_source_id": r["human_source_id"],
        "donor_ids": r["donor_ids"],
    })

out = V2 / "holdout_v2_1.jsonl"
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"rows: {len(rows)} (base {len(base)} + polished {len(polished)} + hybrids {len(hybrids)})")
print("hybrid doc_label=1:", sum(1 for h in hybrids if h["doc_label"] == 1))
print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())
