"""Deterministically pick 10 comparison samples and score them via the live server.

Writes data/comparison/comparison_samples.json:
  [{"id", "label" (0 human/1 ai), "genre", "source", "text", "ai_sniper": {...}}]
Balanced 5 AI (one per generator family where available) / 5 human
(Gutenberg fiction/science/diary + two Wikipedia pre-2018 intros).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
HUMAN_PATH = ROOT / "data" / "corpus" / "human_pre2018.jsonl"
AI_PATH = ROOT / "data" / "corpus" / "ai_generated.jsonl"
OUT_PATH = ROOT / "data" / "comparison" / "comparison_samples.json"
ENDPOINT = "http://127.0.0.1:8755/ensemble/inspect"


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    ai_rows = read_rows(AI_PATH)
    human_rows = read_rows(HUMAN_PATH)

    picks: list[dict] = []
    used_models: set[str] = set()
    for row in ai_rows:
        model = row.get("model", "")
        if model in used_models:
            continue
        used_models.add(model)
        picks.append(row)
    # top up to exactly 5 when fewer distinct generator families exist
    picked_ids = {row["text"] for row in picks}
    while len(picks) < 5:
        for row in ai_rows:
            if row["text"] not in picked_ids:
                picks.append(row)
                picked_ids.add(row["text"])
                break
        else:
            break

    human_picked = {
        "gutenberg-fiction": None,
        "gutenberg-science": None,
        "gutenberg-diary": None,
        "wiki-1": None,
        "wiki-2": None,
    }
    for row in human_rows:
        title = str(row.get("title", "")).lower()
        if row["source"] == "gutenberg":
            if row.get("genre") == "fiction" and human_picked["gutenberg-fiction"] is None:
                human_picked["gutenberg-fiction"] = row
            elif row.get("genre") == "science" and human_picked["gutenberg-science"] is None:
                human_picked["gutenberg-science"] = row
            elif row.get("genre") == "diary" and human_picked["gutenberg-diary"] is None:
                human_picked["gutenberg-diary"] = row
        elif row["source"] == "wikipedia-2017":
            if human_picked["wiki-1"] is None:
                human_picked["wiki-1"] = row
            elif human_picked["wiki-2"] is None:
                human_picked["wiki-2"] = row
    for slot, slot_name in enumerate(human_picked):
        if human_picked[slot_name] is not None:
            picks.append(human_picked[slot_name])
    # top up to 5 from any unpicked human rows (generic genre fallback)
    added = [row for row in human_picked.values() if row is not None]
    for row in human_rows:
        if len([p for p in picks if p["label"] == 0]) >= 5:
            break
        if row in added:
            continue
        picks.append(row)

    samples: list[dict] = []
    id_counts: dict[str, int] = {}
    for row in picks:
        base_id = f"ai-{row['model'].split(':')[0]}" if row["label"] == 1 else (
            f"{row['source'].split('-')[0]}-{row.get('genre', row.get('title', 'x'))}"
        )
        id_counts[base_id] = id_counts.get(base_id, 0) + 1
        sample_id = base_id if id_counts[base_id] == 1 else f"{base_id}-{id_counts[base_id]}"
        samples.append({"id": sample_id, "label": row["label"], "text": row["text"]})

    for sample in samples:
        response = httpx.post(
            ENDPOINT, json={"text": sample["text"]}, timeout=120.0,
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
        sample["ai_sniper"] = {
            "ai_likelihood": round(payload["ai_likelihood"], 1),
            "verdict": payload["verdict"],
            "layer_scores": payload["layer_scores"],
        }
        print(f"{sample['id']}: {payload['ai_likelihood']:.1f}% {payload['verdict']}", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, ensure_ascii=False, indent=2)
    print(f"\n{len(samples)} samples scored -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
