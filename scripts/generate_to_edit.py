"""Generate the 25 Step-4 edit targets immediately (independent of the main run).

Uses the frozen generator set (minimax / deepseek-v4-pro cloud models) with the
same prompt machinery as scripts/generate_ai_posts.py, topics from the sampled
subreddit spread. Writes data/heldout/private/to_edit.jsonl ONCE (never
overwrites an existing file), so Erica can start hand-editing right away.
The main AI slice (150 posts) continues generating separately; the 25 here are
a documented side allocation (FROZEN.json ai_generator note).
"""

from __future__ import annotations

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
EDIT_MODELS = ["minimax-m3.1-flash:cloud", "deepseek-v4-pro:cloud"]
COUNT = 25
SEED = 444555

forbidden = build_forbidden_index(
    [ROOT / p for p in (
        "data/calibration.jsonl",
        "data/calibration_layer4.jsonl",
        "data/corpus/human_pre2018.jsonl",
        "data/corpus/ai_generated.jsonl",
        "data/heldout/heldout_layer4.jsonl",
    )]
)

if (PRIVATE / "to_edit.jsonl").exists():
    print("to_edit.jsonl already exists - not overwriting.")
    raise SystemExit(0)

out_path = PRIVATE / "to_edit.jsonl"
rng = random.Random(SEED)
topics = json.loads((PRIVATE / "topic_list.json").read_text(encoding="utf-8"))
human_rows = [json.loads(line) for line in (PRIVATE / "human_posts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
buckets_seen = sorted({row["bucket"] for row in human_rows})

rows: list[dict] = []
attempts = 0
per_bucket = {bucket: COUNT // len(buckets_seen) for bucket in buckets_seen}
per_bucket[buckets_seen[-1]] += COUNT - sum(per_bucket.values())

while len(rows) < COUNT and attempts < COUNT * 8:
    attempts += 1
    bucket = buckets_seen[min(len(rows) // max(1, COUNT // len(buckets_seen)), len(buckets_seen) - 1)]
    subreddit = rng.choice(topics)
    style, system, user = build_prompt(rng, subreddit, bucket)
    model = EDIT_MODELS[(len(rows) + attempts) % len(EDIT_MODELS)]
    try:
        raw = chat(model, system, user, temperature=round(rng.uniform(0.7, 1.1), 2))
    except httpx.HTTPError as error:
        print(f"retry after http error ({model}): {str(error)[:120]}")
        continue
    text = strip_think(raw).strip().strip('"')
    if acceptable(text):
        continue
    rows.append(
        {
            "model": model,
            "style": style,
            "subreddit_topic": subreddit,
            "bucket": bucket,
            "words": word_count(text),
            "text": text,
        }
    )
    print(f"to-edit-{len(rows):02d} via {model} [{bucket}] {rows[-1]['words']}w")

if len(rows) < COUNT:
    raise SystemExit(f"only generated {len(rows)}/{COUNT} edit targets")

assert_no_leakage([{"id": index, "text": row["text"]} for index, row in enumerate(rows)], forbidden)

final = []
for index, row in enumerate(rows, start=1):
    final.append({"id": f"to-edit-{index:02d}", "label": 1, "category": "ai", **row})
out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final), encoding="utf-8")
print(f"wrote {len(final)} edit targets -> {out_path}")
print("Hand-edit each: reword some sentences, add a personal detail, fix tone.")
print("Save as data/heldout/private/edited.jsonl with the SAME ids when done.")
