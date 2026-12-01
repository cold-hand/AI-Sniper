"""Build the 20-text ZeroGPT manual-paste pack + answer key.

Outputs (under data/calibration_v2/zerogpt_pack/):
  paste_ready.txt  - numbered texts with word counts, ready to paste one by one
  key.txt          - item -> true label / category / source row id

Selection (fixed seed, stratified):
  5 fully-AI (v2 holdout, mix of buckets/models)
  5 hybrids (doc_label=1 splice hybrids)
  5 human (v2 holdout humans: 1 short / 2 mid / 2 long)
  5 polished heavy (v2/v2.1 holdout)
NOTE: items 16-20 are real human-authored Reddit text (Webis-TLDR-17, CC BY 4.0).
Pasting them into a third-party service ships other people's words to it - your call.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/calibration_v2"
OUT = DATA / "zerogpt_pack"
SEED = 20261130

rng = random.Random(SEED)
rows = [json.loads(l) for l in (DATA / "holdout_v2_1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

def text_of(row):
    if row.get("text"):
        return row["text"]
    units = row["sentence_units"]
    return ("\n\n" if any("\n" in u for u in units) else " ").join(units)


def words(t: str) -> int:
    return len(t.split())


def pick(items, n):
    pool = list(items)
    rng.shuffle(pool)
    out, used = [], 0
    while len(out) < n and pool:
        out.append(pool.pop())
        used += 1
    return out


ai_rows = [r for r in rows if r["category"] == "ai"]
hybrids = [r for r in rows if str(r.get("category")) == "hybrid" and r.get("doc_label") == 1]
humans = [r for r in rows if r["category"] == "human"]
polished_heavy = [r for r in rows if r["category"] == "polished-heavy"]

short = [r for r in humans if words(text_of(r)) < 100]
mid = [r for r in humans if 100 <= words(text_of(r)) <= 300]
longer = [r for r in humans if words(text_of(r)) > 300]

picked = (
    pick(ai_rows, 5)
    + pick(hybrids, 5)
    + pick(short, 1) + pick(mid, 2) + pick(longer, 2)
    + pick(polished_heavy, 5)
)
assert len(picked) == 20, f"only got {len(picked)} items"

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "paste_ready.txt", "w", encoding="utf-8") as f:
    f.write("AI-SNIPER x ZeroGPT manual spot-check\n")
    f.write("Paste each TEXT block into zerogpt.com one at a time; record its verdict next to the number.\n")
    f.write("Chunks are separated by lines of =====.\n\n")
    for i, row in enumerate(picked, 1):
        f.write(f"===== ITEM {i:02d} ({words(text_of(row))} words) =====\n{text_of(row)}\n\n")
with open(OUT / "key.txt", "w", encoding="utf-8") as f:
    f.write("item\tholdout_id\ttrue_label\tcategory\tsource\n")
    for i, row in enumerate(picked, 1):
        label = "AI" if row["label"] == 1 else "HUMAN"
        source = row.get("model") or "+".join(row.get("donor_ids", []))
        f.write(f"{i:02d}\t{row.get('id')}\t{label}\t{row.get('category')}\t{source}\n")
print("wrote", OUT / "paste_ready.txt", "and", OUT / "key.txt")
from collections import Counter
print(Counter(r["category"] for r in picked))
