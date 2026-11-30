"""Sample FRESH human v2 rows from Webis-TLDR-17 (build inputs for recalibration).

Same funnel as sample_human_posts.py (md5 gate, filters, bucket quotas,
per-subreddit cap, anonymization) with a NEW selection seed, and the leakage
gate extended to everything we must never touch during v2 fitting:
old calibration corpora + the FROZEN evaluation set (heldout v1) + the v2
outs themselves on re-run.

Output: data/calibration_v2/human_v2.jsonl  (fields carry split: train|holdout)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hashlib
import random

from ai_sniper.evaluation.anonymize import anonymize
from ai_sniper.evaluation.corpus_filters import LENGTH_BUCKETS, length_bucket, looks_rejectable, word_count
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index

OUT_DIR = ROOT / "data/calibration_v2"
WEBIS_ZIP = Path("D:/corpus-webis-tldr-17.zip")
WEBIS_MD5 = "e2fb1d5026cdb895ea640bdb134d0398"

SEED = 20261115
TOTAL = 280  # 180 train + 100 holdout
MAX_PER_SUBREDDIT = 8
HOLDOUT_MOD = 28  # every 28th row (indices % 28 == 0) -> holdout → 10/280... adjusted below

forbidden = build_forbidden_index(
    [ROOT / p for p in (
        "data/calibration.jsonl",
        "data/calibration_layer4.jsonl",
        "data/heldout/private/human_posts.jsonl",
        "data/heldout/private/polish_source_pool.jsonl",
        "data/heldout/private/ai_posts.jsonl",
        "data/heldout/private/ai_posts_remaining.jsonl",
        "data/heldout/private/to_edit.jsonl",
        "data/heldout/private/hybrids.jsonl",
        "data/heldout/private/polished_posts.jsonl",
        "data/heldout/results/checkpoint.jsonl",
        "data/comparison/comparison_samples.json",
        "data/comparison/hybrid_samples.json",
    )]
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=TOTAL)
    args = parser.parse_args()

    import zipfile
    import collections

    zip_path = WEBIS_ZIP
    digest = hashlib.md5()
    with open(zip_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    assert digest.hexdigest() == WEBIS_MD5, f"corpus md5 mismatch: {digest.hexdigest()}"
    print("md5 ok")

    buckets_wanted = ["under-100", "100-300", "over-300"]
    per_bucket = args.total // 3
    remainder = args.total % 3

    counts = collections.Counter()
    subreddit_counts: collections.Counter[str] = collections.Counter()
    seen_hashes: set[str] = set()
    rng = random.Random(SEED)
    selected: list[dict] = []

    with zipfile.ZipFile(zip_path) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".json"))
        with archive.open(member) as raw:
            for raw_line in raw:
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                title = str(row.get("normalizedTitle") or row.get("title") or "").strip()
                body = str(row.get("body") or row.get("text") or row.get("selftext") or "").strip()
                text = f"{title}\n\n{body}".strip() if body and body != title else title
                if not text:
                    continue
                words = word_count(text)
                if words < 25:
                    continue
                bucket = length_bucket(words)
                if counts[bucket] >= per_bucket + (1 if remainder > 0 and bucket == "over-300" else 0):
                    continue
                if looks_rejectable(text):
                    continue
                subreddit = str(row.get("subreddit") or row.get("subreddit_name") or "unknown").strip()
                if not subreddit or subreddit_counts[subreddit] >= MAX_PER_SUBREDDIT:
                    continue
                anonymized = anonymize(text)
                key = hashlib.sha256(anonymized.lower().encode()).hexdigest()
                if key in seen_hashes:
                    continue
                selected.append({"text": anonymized, "subreddit": subreddit, "bucket": bucket, "bucket_words": words, "_order": rng.random()})
                seen_hashes.add(key)
                counts[bucket] += 1
                subreddit_counts[subreddit] += 1
                if sum(counts.values()) >= args.total:
                    break

    if sum(counts.values()) < args.total:
        print(f"WARNING: only {sum(counts.values())} collected (wanted {args.total})")

    # leakage gate: fresh texts must not collide with existing sealed data
    assert_no_leakage([{"id": str(i), "text": row["text"]} for i, row in enumerate(selected)], forbidden)

    rows = []
    for index, row in enumerate(selected):
        rows.append(
            {
                "id": f"vh2-{index:04d}",
                "label": 0,
                "category": "human",
                "subreddit": row["subreddit"],
                "bucket": row["bucket"],
                "words": row["bucket_words"],
                "split": "train",
                "text": row["text"],
            }
        )
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["split"] = "train" if index < 180 else "holdout"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "human_v2.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    train_n = sum(1 for r in rows if r["split"] == "train")
    holdout_n = len(rows) - train_n
    print(f"wrote {len(rows)} humans to {out} (train {train_n} / holdout {holdout_n}); subreddits={len(subreddit_counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
