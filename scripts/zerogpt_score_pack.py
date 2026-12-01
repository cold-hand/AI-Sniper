"""Score the 20 ZeroGPT-paste items against AI-Sniper's frozen-run decisions.

Reads the ZeroGPT verdicts from key.txt (zerogpt column), pulls our ai_likelihood /
estimated_ai_share / flag_for_review from the frozen checkpoint by positional
alignment with the evaluator's iteration order, prints a comparison table.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/calibration_v2"

rows = [json.loads(l) for l in (DATA / "holdout_v2_1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
eval_order = (
    [r for r in rows if r["category"] == "human"]
    + [r for r in rows if str(r["category"]).startswith("polished")]
    + [r for r in rows if r["category"] == "ai"]
    + [r for r in rows if str(r["category"]) == "hybrid"]
)
ckpt = [json.loads(l) for l in (DATA / "results_v2_1" / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(ckpt) == len(eval_order) == 287

key = [l.split("\t") for l in (DATA / "zerogpt_pack" / "key.txt").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
header = (DATA / "zerogpt_pack" / "key.txt").read_text(encoding="utf-8").splitlines()[0].split("\t")
zg_idx = header.index("zerogpt")

# map (id, model-tag) -> eval indices, consumed in key order; ai2-ids repeat across generators
from collections import defaultdict
by_key: dict[tuple, list[int]] = defaultdict(list)
for i, r in enumerate(eval_order):
    tag = r.get("model") or ""
    by_key[(r.get("id"), tag)].append(i)
    by_key[(r.get("id"), "")].append(i)  # fallback bucket
consumed: dict[tuple, int] = defaultdict(int)

print(f"{'item':>4} {'label':<6} {'cat':<14} {'zerogpt':>8} {'sniper':>8} {'share%':>7} {'flag':>5}")
zg_list, flag_list, truth_list = [], [], []
for row in key:
    item, hid, true_label, category, source = row[0], row[1], row[2], row[3], row[4]
    k = (hid, source) if (hid, source) in by_key else (hid, "")
    idx = by_key[k][consumed[k]]
    consumed[k] += 1
    ck = ckpt[idx]
    ai_like = ck["ai_likelihood"]
    share = ck["estimated_ai_share"]
    flag = bool(ck.get("flag_for_review"))
    zg = row[zg_idx].strip()
    print(f"{item:>4} {true_label:<6} {category:<14} {zg:>8} {ai_like:8.1f} {share:7.1f} {'FLAG' if flag else 'ok':>5}")
    zg_list.append(float(zg.rstrip("%")) / 100.0)
    flag_list.append(flag)
    truth_list.append(1 if true_label == "AI" else 0)


def rate(pick, want):
    idx = [i for i, t in enumerate(truth_list) if t == want]
    return sum(pick[i] for i in idx) / max(1, len(idx))


print()
print(f"zerogpt recall(AI) {rate([z >= 0.5 for z in zg_list], 1):.2f} | FPR (human+polished) {rate([z >= 0.5 for z in zg_list], 0):.2f}")
print(f"  AI items:   {[f'{z*100:.1f}%' for z, t in zip(zg_list, truth_list) if t == 1]}")
print(f"  HUM items:  {[f'{z*100:.1f}%' for z, t in zip(zg_list, truth_list) if t == 0]}")
print(f"sniper flag recall(AI) {rate(flag_list, 1):.2f} ({sum(1 for f, t in zip(flag_list, truth_list) if f and t == 1)}/10) | flags on negatives: {[i+1 for i, (f, t) in enumerate(zip(flag_list, truth_list)) if f and t == 0]}")
