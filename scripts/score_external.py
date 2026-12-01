"""Score external (open-weights) AI-text detectors on the frozen v2.1 holdout.

Reference points only - none of these is a like-for-like competitor claim.
Writes data/calibration_v2/results_v2_1/external_comparison.md + external_<name>.jsonl
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/calibration_v2"
OUT_DIR = DATA / "results_v2_1"
HOLDOUT = DATA / "holdout_v2_1.jsonl"

MODELS = {
    "roberta-openai-detector": "openai-community/roberta-base-openai-detector",
    "chatgpt-detector-roberta": "Hello-SimpleAI/chatgpt-detector-roberta",
    "fakespot-roberta-base": "fakespot-ai/roberta-base-ai-text-detection-v1",
}

AI_LABEL_HINTS = ("fake", "ai", "chatgpt", "generated", "llm", "machine", "gpt")


def load_rows():
    raw = []
    for line in HOLDOUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("text"):
            units = row["sentence_units"]
            row["text"] = ("\n\n" if any("\n" in u for u in units) else " ").join(units)
        raw.append(row)
    # match the evaluator's iteration order: humans, polished, ai, then hybrids
    humans = [r for r in raw if r["category"] == "human"]
    polished = [r for r in raw if str(r["category"]).startswith("polished")]
    ai = [r for r in raw if r["category"] == "ai"]
    hybrids = [r for r in raw if str(r["category"]) == "hybrid"]
    return humans + polished + ai + hybrids


def pick_ai_index(id2label: dict[int, str]) -> int:
    for idx, label in sorted(id2label.items()):
        low = str(label).lower()
        if any(h in low for h in AI_LABEL_HINTS):
            return int(idx)
    return int(max(id2label))


def auc(y_true, scores) -> float:
    """Mann-Whitney AUC (rank-based, tie-safe)."""
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos_ranks = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main() -> None:
    rows = load_rows()
    print(f"holdout rows: {len(rows)}")
    y = [1 if r["label"] == 1 else 0 for r in rows]
    ckpt_path = DATA / "results_v2_1" / "checkpoint.jsonl"
    if ckpt_path.exists():
        ck_rows = [json.loads(l) for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # ids collide across generator files (see FROZEN_V2_1); align by row ORDER,
        # which is deterministic (both iterate holdout_v2_1.jsonl in the same sequence)
        our_scores = [ck["ai_likelihood"] for ck in ck_rows]
        our_auc = auc(y, our_scores) if len(our_scores) == len(rows) else float("nan")
    else:
        our_auc = float("nan")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = []
    for name, repo in MODELS.items():
        print(f"loading {repo} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo).to(device).eval()
        ai_idx = pick_ai_index(model.config.id2label)
        print(f"  id2label={model.config.id2label} -> AI index {ai_idx}", flush=True)
        scores = []
        with torch.no_grad():
            for start in range(0, len(rows), 16):
                batch = [r["text"] for r in rows[start:start + 16]]
                enc = tok(batch, truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
                logits = model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, ai_idx].float().cpu().tolist()
                scores.extend(probs)
        (OUT_DIR / f"external_{name}.jsonl").write_text(
            "".join(json.dumps({"id": r["id"], "label": r["label"], "category": r["category"], "score": s}) + "\n" for r, s in zip(rows, scores)),
            encoding="utf-8",
        )
        aucs = auc(y, scores)
        flagged = [s >= 0.5 for s in scores]
        fpr = sum(1 for r, f in zip(rows, flagged) if f and r["label"] == 0) / max(1, sum(1 for r in rows if r["label"] == 0))
        tnr = sum(1 for r, f in zip(rows, flagged) if not f and r["label"] == 0) / max(1, sum(1 for r in rows if r["label"] == 0))
        tpr = sum(1 for r, f in zip(rows, flagged) if f and r["label"] == 1) / max(1, sum(1 for r in rows if r["label"] == 1))
        table.append((name, aucs, fpr, tnr, tpr))
        print(f"  AUC={aucs:.3f} FPR@0.5={fpr:.3f} TPR@0.5={tpr:.3f}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    lines = ["# External detector comparison on frozen v2.1 holdout (287 rows)",
             "",
             "Same rows, same labels for every model. AI-score = probability of the model's AI/fake/chatgpt label. AI-Sniper row uses ai_likelihood from the checkpoint.",
             "",
             "| detector | ROC-AUC | FPR @0.5 | TPR @0.5 |",
             "|---|---|---|---|",
             f"| AI-Sniper v2 (ai_likelihood) | {our_auc:.3f} | n/a* | n/a* |"]
    for name, aucs, fpr, tnr, tpr in table:
        lines.append(f"| {name} | {aucs:.3f} | {fpr:.3f} | {tpr:.3f} |")
    lines += ["", "*AI-Sniper uses its own review rule (likelihood>65 AND share>=70), not a 0.5 threshold; see results_v2_1/summary.md.",
              "", "These are reference points on one English, Reddit-style holdout; all three open models were trained on pre-2024 data and are expected to degrade on 2026-era cloud-model text."]
    (OUT_DIR / "external_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
