"""Step-0 diagnostic: is there ANY separable signal in the current features?

Scores the frozen held-out set (data/heldout/private/*.jsonl, the exact rows
used by the frozen eval - same loading logic) through the running server and
reports per-feature AUC plus a 5-fold CV logistic ceiling. Read-only: no
weights are touched, results carry ids + numbers only, never text.

Usage: python scripts/diagnose_heldout.py
Writes: data/heldout/results/diagnostic.json (aggregate numbers only)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/heldout/private"
RESULTS = ROOT / "data/heldout/results"
OUT = RESULTS / "diagnostic.json"
BASE = "http://127.0.0.1:8755"


def load_slice(name: str) -> list[dict]:
    rows = []
    for line in (PRIVATE / name).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        rows.append(json.loads(stripped))
    return rows


def load_hybrids() -> list[dict]:
    hybrids = []
    for row in load_slice("hybrids.jsonl"):
        joiner = "\n\n" if any("\n" in u for u in row["sentence_units"]) else " "
        hybrids.append(
            {
                "id": row["id"],
                "label": int(row["doc_label"]),
                "category": f"hybrid-{row['kind']}",
                "text": joiner.join(row["sentence_units"]),
            }
        )
    return hybrids


def all_rows() -> list[dict]:
    rows: list[dict] = []
    for row in load_slice("human_posts.jsonl"):
        rows.append({"id": row["id"], "label": 0, "category": "human", "text": row["text"]})
    for row in load_slice("polished_posts.jsonl"):
        rows.append({"id": row["id"], "label": 0, "category": f"polished-{row['strength']}", "text": row["text"]})
    for row in load_slice("ai_posts_remaining.jsonl"):
        rows.append({"id": row["id"], "label": 1, "category": "ai", "text": row["text"]})
    for row in load_slice("to_edit.jsonl"):
        rows.append({"id": row["id"], "label": 1, "category": "ai_edited", "text": row["text"]})
    rows.extend(load_hybrids())
    return rows


def rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    positives = labels == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    rows = all_rows()
    print(f"scoring {len(rows)} rows through the live server...")
    client = httpx.Client(timeout=300.0)
    records = []
    for index, row in enumerate(rows, start=1):
        ensemble = client.post(f"{BASE}/ensemble/inspect", json={"text": row["text"]}).json()
        layer2 = client.post(f"{BASE}/layer2/inspect", json={"text": row["text"]}).json()
        features = dict(ensemble.get("layer_scores", {}))
        features["desklib_logit_raw"] = float(layer2.get("score", 0.0))
        features["ai_likelihood"] = float(ensemble.get("ai_likelihood", 0.0))
        features["estimated_ai_share"] = float(ensemble.get("estimated_ai_share") or 0.0)
        records.append({"id": row["id"], "label": row["label"], "category": row["category"], "features": features})
        if index % 25 == 0:
            print(f"  {index}/{len(rows)}", flush=True)

    labels = np.array([r["label"] for r in records], dtype=int)
    feature_names = sorted({name for r in records for name in r["features"]})
    matrix = np.array([[r["features"].get(n, 0.0) for n in feature_names] for r in records], dtype=float)

    per_feature = {}
    for col, name in enumerate(feature_names):
        per_feature[name] = {"auc": round(rank_auc(labels, matrix[:, col]), 4)}

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict

        model = LogisticRegression(max_iter=2000, C=1.0)
        proba = cross_val_predict(model, matrix, labels, cv=5, method="predict_proba")[:, 1]
        cv_auc = round(rank_auc(labels, proba), 4)
    except Exception as error:  # diagnostics only
        cv_auc = f"unavailable: {error}"

    report = {
        "n_rows": len(records),
        "n_positive": int(labels.sum()),
        "per_feature_auc": per_feature,
        "cv5_logistic_auc": cv_auc,
        "mean_feature_by_label": {
            name: {
                "label0_mean": float(matrix[labels == 0, col].mean()),
                "label1_mean": float(matrix[labels == 1, col].mean()),
            }
            for col, name in enumerate(feature_names)
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for name, values in sorted(per_feature.items(), key=lambda kv: -abs(kv[1]["auc"] - 0.5)):
        print(f"  {name:30s} AUC {values['auc']:.4f}")
    print(f"  cv5 logistic AUC: {cv_auc}")


if __name__ == "__main__":
    main()
