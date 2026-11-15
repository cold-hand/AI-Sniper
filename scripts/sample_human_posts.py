"""Build the held-out human slice (label 0) from Webis-TLDR-17 or an Eric-supplied dump.

Inputs (first match wins):
  1. data/heldout/private/human_posts_raw.jsonl  (rows: {"text": str, "subreddit": str, "id": str})
  2. D:/corpus-webis-tldr-17.zip                 (Webis-TLDR-17, license CC BY 4.0)

Outputs:
  data/heldout/private/human_posts.jsonl   - the final 150 selected posts
  data/heldout/private/human_posts_raw.jsonl - normalized raw rows (only written in mode 2)

Privacy: texts are anonymized (usernames/first names -> placeholders) BEFORE
anything is written, and everything stays under data/heldout/private/ (gitignored).
Leakage: every selected text is checked against the calibration/comparison corpus
(exact normalized hash + 12-word shingles) and the script FAILS on any collision.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.anonymize import anonymize
from ai_sniper.evaluation.corpus_filters import (
    LENGTH_BUCKETS,
    length_bucket,
    looks_rejectable,
    word_count,
)
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index

PRIVATE = ROOT / "data/heldout/private"
MIN_WORDS = 25
PER_BUCKET = 50
MAX_PER_SUBREDDIT = 8
SEED = 20261114

# Calibration + comparison + prior held-out data that must not be re-used.
FORBIDDEN_SOURCES = [
    "data/calibration.jsonl",
    "data/calibration_layer4.jsonl",
    "data/calibration_matrix.jsonl",
    "data/corpus/human_pre2018.jsonl",
    "data/corpus/ai_generated.jsonl",
    "data/heldout/heldout_layer4.jsonl",
    "data/comparison/comparison_samples.json",
    "data/comparison/hybrid_samples.json",
]


def load_forbidden() -> list:
    paths = [ROOT / relative for relative in FORBIDDEN_SOURCES]
    known = build_forbidden_index(paths)
    print(f"forbidden index: {len(known.text_hashes)} text hashes, {len(known.shingle_hashes)} 12-word shingles")
    return known


def iter_raw_rows() -> itertools.chain:
    """Yield raw candidate rows from the Eric dump or the Zenodo zip."""
    eric_dump = PRIVATE / "human_posts_raw.jsonl"
    if eric_dump.exists():
        print(f"using Eric-supplied dataset: {eric_dump}")
        for line in eric_dump.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    zip_path = Path("D:/corpus-webis-tldr-17.zip")
    expected_md5 = "e2fb1d5026cdb895ea640bdb134d0398"
    import hashlib

    digest = hashlib.md5()
    with zip_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_md5:
        raise SystemExit(f"Webis-TLDR-17 zip md5 mismatch: {digest.hexdigest()} != {expected_md5}")
    print(f"using Webis-TLDR-17 (md5 verified): {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".jsonl"))
        print(f"streaming member: {member}")
        with archive.open(member) as raw_text:
            for line in raw_text:
                if not line.strip():
                    continue
                yield json.loads(line)


def harvest_candidates(raw_rows, wanted_buckets: dict[str, int]) -> list[dict]:
    """Filter, dedupe, anonymize; keep a deterministic reserve of candidates."""
    rng = random.Random(SEED)
    seen_text = set()
    seen_id = set()
    per_subreddit: dict[str, int] = {}
    candidates: list[dict] = []
    scanned = 0
    for row in raw_rows:
        scanned += 1
        if scanned % 200_000 == 0:
            print(f"scanned {scanned} rows, kept {len(candidates)} candidates")
        text = str(row.get("content") or row.get("body") or row.get("selftext") or "")
        title = str(row.get("title") or "")
        subreddit = str(row.get("subreddit") or "?")
        post = (f"{title}\n\n{text}" if title else text).strip()
        words = word_count(post)
        if words < MIN_WORDS or words < 12:
            continue
        reason = looks_rejectable(post)
        if reason:
            continue
        normalized = " ".join(post.lower().split())
        fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if fingerprint in seen_text:
            continue
        source_id = str(row.get("id") or row.get("doc_id") or "")
        if source_id and source_id in seen_id:
            continue
        if per_subreddit.get(subreddit, 0) >= MAX_PER_SUBREDDIT:
            continue
        masked, replacements = anonymize(f"{title}\n{text}" if title else text)
        seen_text.add(fingerprint)
        if source_id:
            seen_id.add(source_id)
        per_subreddit[subreddit] = per_subreddit.get(subreddit, 0) + 1
        candidates.append(
            {
                "source_row_id": source_id,
                "subreddit": subreddit,
                "post_text": masked.replace("\\n", "\n"),
                "words": words,
                "bucket": length_bucket(words),
                "_anon_replacements": replacements,
                "_fingerprint": fingerprint,
                "_rng_order": rng.random(),
            }
        )
    print(f"scanned {scanned} raw rows -> {len(candidates)} candidates across {len(per_subreddit)} subreddits")
    return candidates


def main() -> None:
    global MAX_PER_SUBREDDIT
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bucket", type=int, default=PER_BUCKET)
    parser.add_argument("--max-per-subreddit", type=int, default=MAX_PER_SUBREDDIT)
    cli = parser.parse_args()
    MAX_PER_SUBREDDIT = int(cli.max_per_subreddit or MAX_PER_SUBREDDIT)

    PRIVATE.mkdir(parents=True, exist_ok=True)
    forbidden = load_forbidden()

    targets = {bucket: int(cli.per_bucket or PER_BUCKET) for bucket in LENGTH_BUCKETS}
    candidates = harvest_candidates(iter_raw_rows(), targets)

    # Deterministic ordering: bucket-major, then the seeded shuffle order.
    candidates.sort(key=lambda c: (LENGTH_BUCKETS.index(c["bucket"]), c["_rng_order"]))
    rng = random.Random(SEED)
    selected: list[dict] = []
    counts = {bucket: 0 for bucket in LENGTH_BUCKETS}
    subreddits_used: dict[str, int] = {}
    reserved = candidates[:]
    rng.shuffle(reserved)
    for candidate in reserved:
        bucket = candidate["bucket"]
        if counts[bucket] >= targets[bucket]:
            continue
        subreddit = candidate["subreddit"]
        if subreddits_used.get(subreddit, 0) >= MAX_PER_SUBREDDIT:
            continue
        counts[bucket] += 1
        subreddits_used[subreddit] = subreddits_used.get(subreddit, 0) + 1
        selected.append(candidate)
        if all(counts[b] >= targets[b] for b in LENGTH_BUCKETS):
            break

    missing = {b: targets[b] - counts[b] for b in LENGTH_BUCKETS if counts[b] < targets[b]}
    print(f"selected {len(selected)} posts: {counts}; unfilled buckets: {missing or 'none'}")
    if missing:
        raise SystemExit(f"corpus exhausted before hitting targets: {missing}")

    # Second slice for Step 3 (AI-polished): 60 posts DISJOINT from the 150.
    polish_targets = {bucket: 20 for bucket in LENGTH_BUCKETS}
    selected_ids = {row["_fingerprint"] for row in selected}
    polish_used_subs = dict(subreddits_used)
    polish_counts = {bucket: 0 for bucket in LENGTH_BUCKETS}
    polish_selected: list[dict] = []
    for candidate in reserved:
        fingerprint = candidate["_fingerprint"]
        if fingerprint in selected_ids:
            continue
        bucket = candidate["bucket"]
        if polish_counts[bucket] >= polish_targets[bucket]:
            continue
        subreddit = candidate["subreddit"]
        if polish_used_subs.get(subreddit, 0) >= MAX_PER_SUBREDDIT:
            continue
        selected_ids.add(fingerprint)
        polish_used_subs[subreddit] = polish_used_subs.get(subreddit, 0) + 1
        polish_counts[bucket] += 1
        polish_selected.append(candidate)
        if all(polish_counts[b] >= polish_targets[b] for b in LENGTH_BUCKETS):
            break
    print(f"polish-source pool: {len(polish_selected)} posts {polish_counts} (disjoint from the main 150)")

    # Leakage gate (fail loudly; spec forbids silent retries).
    samples = [{"id": "candidate", "text": row["post_text"]} for row in selected]
    samples += [{"id": "polish-candidate", "text": row["post_text"]} for row in polish_selected]
    assert_no_leakage(samples, forbidden)

    rows = []
    for index, row in enumerate(selected, start=1):
        rows.append(
            {
                "id": f"human-{index:03d}",
                "label": 0,
                "category": "human",
                "subreddit": row["subreddit"],
                "bucket": row["bucket"],
                "words": row["words"],
                "text": row["post_text"],
                "source_row_id": row["source_row_id"],
                "dataset": "webis-tldr-17" if row["source_row_id"] else "eric-dump",
                "anon_replacements": row["_anon_replacements"],
            }
        )
    (PRIVATE / "human_posts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    polish_rows = []
    for index, row in enumerate(polish_selected, start=1):
        polish_rows.append(
            {
                "id": f"polish-src-{index:03d}",
                "subreddit": row["subreddit"],
                "bucket": row["bucket"],
                "words": row["words"],
                "text": row["post_text"],
                "source_row_id": row["source_row_id"],
                "dataset": "webis-tldr-17" if row["source_row_id"] else "eric-dump",
            }
        )
    (PRIVATE / "polish_source_pool.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in polish_rows), encoding="utf-8"
    )

    subreddits = sorted({row["subreddit"] for row in rows})
    (PRIVATE / "topic_list.json").write_text(json.dumps(subreddits, indent=2) + "\n", encoding="utf-8")

    top_subs = sorted(subreddits_used.items(), key=lambda kv: -kv[1])[:25]
    print(f"wrote {len(rows)} human posts, {len(polish_rows)} polish sources; topic list: {len(subreddits)} subreddits")
    print(f"distinct subreddits: {len(subreddits_used)}; top: {top_subs}")
    total_words = sum(r["words"] for r in rows)
    print(f"mean words: {total_words / len(rows):.0f}")


if __name__ == "__main__":
    main()
