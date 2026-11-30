"""Holdout hybrids for the v2.1 evaluation (36 splices from holdout-only sources).

Sources (all unseen by every fitting run):
  - humans: shortest 36 v2 HOLDOUT humans not already used to create a polished row
  - AI donors: v2 HOLDOUT AI rows (90 across minimax / deepseek / kimi)

Output: data/calibration_v2/hybrids_holdout_v2.jsonl with rows in the shape
evaluate_heldout.py expects (sentence_units / doc_label / kind / true_ai_word_share /
sentence_labels) plus provenance (human_source_id, donor_ids).
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_hybrids import splice, words  # noqa: E402

PRIVATE = ROOT / "data/calibration_v2"
SEED = 60601
TARGETS = (0.35, 0.60, 0.85)
N_HYBRIDS = 36


def load(name: str):
    path = PRIVATE / name
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("{")]


def main() -> None:
    polished_used = {r.get("source_id") for r in load("polished_v2.jsonl")}
    humans = [r for r in load("human_v2.jsonl") if r["split"] == "holdout" and r["id"] not in polished_used]
    humans.sort(key=lambda r: r["words"])
    picked = humans[:N_HYBRIDS]
    if len(picked) < N_HYBRIDS:
        raise SystemExit(f"not enough unused holdout humans: {len(picked)} < {N_HYBRIDS}")

    donors: list[dict] = []
    for name in ("ai_v2_minimax.jsonl", "ai_v2_deepseek.jsonl", "ai_v2_kimi.jsonl"):
        donors.extend(r for r in load(name) if r["split"] == "holdout")
    if len(donors) < 9:
        raise SystemExit("not enough holdout AI donors")

    rng = random.Random(SEED)
    donors_by_len = sorted(donors, key=lambda r: words(str(r["text"])))

    rows = []
    for index, (human, target) in enumerate(zip(picked, [TARGETS[i % 3] for i in range(N_HYBRIDS)]), start=1):
        n_donors = 5 if target >= 0.6 else 3
        base = len(donors_by_len)
        if target >= 0.6:  # prefer the longest donors for high-share targets
            pool = sorted(donors_by_len, key=lambda r: words(str(r["text"])), reverse=True)
            picks = [pool[(index * n_donors + off) % len(pool)] for off in range(n_donors)]
        else:
            picks = [donors_by_len[(index * 3 + off) % base] for off in range(3)]
        kind = "sentence-splice" if index % 2 else "paragraph-splice"
        result = splice(
            str(human["text"]),
            [str(d["text"]) for d in picks],
            target,
            "sentence" if kind == "sentence-splice" else "paragraph",
            rng,
        )
        rows.append(
            {
                "id": f"hyh2-{index:03d}",
                "sentence_units": result["sentence_units"],
                "sentence_labels": result["sentence_labels"],
                "doc_label": int(result["doc_label"]),
                "kind": kind,
                "true_ai_word_share": result["true_ai_word_share"],
                "target_share": target,
                "human_source_id": human["id"],
                "donor_ids": [d["id"] for d in picks],
            }
        )

    out = PRIVATE / "hybrids_holdout_v2.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    shares = [r["true_ai_word_share"] for r in rows]
    positives = sum(1 for r in rows if r["doc_label"] == 1)
    print(f"wrote {len(rows)} holdout hybrids -> {out}; mean share {sum(shares) / len(shares):.1f}%; doc_label=1 {positives}")


if __name__ == "__main__":
    main()
