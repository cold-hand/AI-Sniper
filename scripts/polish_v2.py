"""Fresh polished-set negatives for the v2 recalibration.

Reads fresh v2 humans (train and holdout splits SEPARATELY so no holdout text
is touched by training), polishes 36 train rows (18 light + 18 heavy) and 24
holdout rows (12 + 12), alternating minimax/deepseek-v4-pro.
Output: data/calibration_v2/polished_v2.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_ai_posts import chat  # noqa: E402
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index  # noqa: E402
from ai_sniper.evaluation.corpus_filters import looks_rejectable, word_count  # noqa: E402
from polish_ai import clean  # noqa: E402
from generate_ai_posts import _STYLES  # noqa: F401  (kept for symmetry; not used here)

PRIVATE = ROOT / "data/calibration_v2"
OUT = PRIVATE / "polished_v2.jsonl"
SEED = 87234

LIGHT = "Fix only grammar and spelling. Keep the writer's wording, rhythm and voice as close as possible. Output plain prose only, no commentary."
HEAVY = "Rewrite for clarity and flow, keeping the meaning and personal details intact. Keep it in the writer's casual Reddit voice. Output plain prose only, no commentary."
_SYSTEMS = "You are a meticulous human copy editor. Output plain prose only, no commentary."


def load_rows(name: str) -> list[dict]:
    path = PRIVATE / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]


def main() -> None:
    rng = random.Random(SEED)
    humans = load_rows("human_v2.jsonl")
    train_humans = [r for r in humans if r["split"] == "train"]
    holdout_humans = [r for r in humans if r["split"] == "holdout"]
    rng.shuffle(train_humans)
    rng.shuffle(holdout_humans)

    plan = [("train", row) for row in train_humans[:36]] + [("holdout", row) for row in holdout_humans[:24]]
    out_rows: list[dict] = []
    if OUT.exists():
        out_rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
        done_keys = {(r["source_id"], r["strength"]) for r in out_rows}
        print(f"resuming: {len(out_rows)} rows already done")
    else:
        done_keys = set()

    with OUT.open("a", encoding="utf-8") as handle:
        for index, (split, source) in enumerate(plan):
            strength = ("light" if index % 2 == 0 else "heavy")
            if (source["id"], strength) in done_keys:
                continue
            model = ("minimax-m3.1-flash:cloud" if (index // 2) % 2 == 0 else "deepseek-v4-pro:cloud")
            system = _SYSTEMS
            prompt = f"{LIGHT if strength == 'light' else HEAVY}\n\nPOST:\n{source['text']}"
            text = ""
            for attempt in range(3):
                try:
                    text = clean(chat(model, system, prompt, temperature=0.2 if strength == "light" else 0.3))
                    break
                except Exception as error:  # noqa: BLE001
                    print(f"attempt {attempt + 1} failed ({model}): {str(error)[:120]}")
            if not text or looks_rejectable(text) or word_count(text) < 20:
                print(f"skip {source['id']} {strength}: unusable output")
                continue
            row = {
                "id": f"polish2-{len(out_rows) + 1:03d}",
                "label": 0,
                "category": "polished",
                "strength": strength,
                "split": split,
                "model": model,
                "subreddit": source["subreddit"],
                "bucket": source["bucket"],
                "words": word_count(text),
                "source_id": source["id"],
                "text": text,
            }
            out_rows.append(row)
            done_keys.add((source["id"], strength))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{row['id']} {strength} [{split}] via {model}: {row['words']}w")

    forbidden = build_forbidden_index(
        [ROOT / p for p in (
            "data/calibration.jsonl",
            "data/calibration_layer4.jsonl",
            "data/heldout/private/human_posts.jsonl",
            "data/heldout/private/ai_posts.jsonl",
            "data/heldout/private/hybrids.jsonl",
            "data/comparison/comparison_samples.json",
        )]
    )
    assert_no_leakage([{"id": r["id"], "text": r["text"]} for r in out_rows], forbidden)
    print(f"total {len(out_rows)} polished rows -> {OUT}")


if __name__ == "__main__":
    main()
