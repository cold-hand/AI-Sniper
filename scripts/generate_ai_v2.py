"""Generate FRESH AI posts for the v2 recalibration corpus.

Reuses the v1 generation machinery but with a fresh seed space and an
explicit train/holdout split, and NEVER touches the frozen held-out set.
Cloud models only (the scoring server holds the GPU). Leakage-gated against
every sealed corpus, including data/heldout/*.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_ai_posts import _WORD_RANGES, acceptable, build_prompt, chat, strip_think  # noqa: E402
from ai_sniper.evaluation.corpus_filters import word_count  # noqa: E402
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index  # noqa: E402

PRIVATE = ROOT / "data/heldout/private"
OUT_DIR = ROOT / "data/calibration_v2"
LENGTH_BUCKETS = ("under-100", "100-300", "over-300")

FORBIDDEN = build_forbidden_index(
    [ROOT / p for p in (
        "data/calibration.jsonl",
        "data/calibration_layer4.jsonl",
        "data/heldout/private/human_posts.jsonl",
        "data/heldout/private/polish_source_pool.jsonl",
        "data/heldout/private/ai_posts.jsonl",
        "data/heldout/private/ai_posts_remaining.jsonl",
        "data/heldout/private/to_edit.jsonl",
        "data/heldout/private/polished_posts.jsonl",
        "data/heldout/private/hybrids.jsonl",
        "data/comparison/comparison_samples.json",
        "data/comparison/hybrid_samples.json",
        "data/calibration_v2/human_v2.jsonl",
    )]
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--per-model", type=int, default=120)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    topics = json.loads((PRIVATE / "topic_list.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    out_path = Path(args.out)
    done = 0
    if out_path.exists():
        done = sum(1 for _ in out_path.open(encoding="utf-8"))
        print(f"resuming with {done} already written")

    rows_per_bucket = args.per_model // 3
    remainder = args.per_model % 3
    targets = {
        "under-100": rows_per_bucket,
        "100-300": rows_per_bucket,
        "over-300": rows_per_bucket + remainder,
    }
    bucket_counts: dict[str, int] = {bucket: 0 for bucket in LENGTH_BUCKETS}
    if done:
        for line in out_path.open(encoding="utf-8"):
            row = json.loads(line)
            bucket_counts[row["bucket"]] += 1

    index = done
    attempts = 0
    with out_path.open("a", encoding="utf-8") as handle:
        while sum(bucket_counts.values()) < args.per_model and attempts < args.per_model * 8:
            attempts += 1
            bucket = max(LENGTH_BUCKETS, key=lambda b: targets[b] - bucket_counts[b])
            if bucket_counts[bucket] >= targets[bucket]:
                break
            subreddit = rng.choice(topics)
            style, system, user = build_prompt(rng, subreddit, bucket)
            try:
                raw = chat(args.model, system, user, temperature=round(rng.uniform(0.7, 1.15), 2))
            except httpx.HTTPError as error:
                print(f"http error: {str(error)[:140]}")
                continue
            text = strip_think(raw).strip().strip('"')
            if acceptable(text):
                continue
            # 3:1 train:holdout assignment per model
            split = "train" if index % 4 else "holdout"
            row = {
                "id": f"ai2-{index + 1:04d}",
                "label": 1,
                "category": "ai",
                "split": split,
                "model": args.model,
                "style": style,
                "subreddit_topic": subreddit,
                "bucket": bucket,
                "words": word_count(text),
                "text": text,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            bucket_counts[bucket] += 1
            index += 1
            if index % 10 == 0:
                print(f"{args.model}: {index}/{args.per_model}", flush=True)

    rows = [json.loads(line) for line in out_path.open(encoding="utf-8") if line.strip()]
    assert_no_leakage([{"id": r["id"], "text": r["text"]} for r in rows], FORBIDDEN)
    print(f"done {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
