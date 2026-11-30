"""Extra polished HOLDOUT negatives for the v2.1 evaluation (36 rows).

Uses holdout humans that were NOT already polished in polished_v2.jsonl and
NOT earmarked for hybrid splicing (the hybrid builder takes the 36 shortest
unused holdout humans; this script takes the next 36).
Output: data/calibration_v2/polished_v2b.jsonl  (ids polish2b-###)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_ai_posts import chat  # noqa: E402
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index  # noqa: E402
from ai_sniper.evaluation.corpus_filters import looks_rejectable, word_count  # noqa: E402
from polish_ai import clean  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/calibration_v2"
OUT = PRIVATE / "polished_v2b.jsonl"
EXPECT_TOTAL = 36

LIGHT = "Fix only grammar and spelling. Keep the writer's wording, rhythm and voice as close as possible. Output plain prose only, no commentary."
HEAVY = "Rewrite for clarity and flow, keeping the meaning and personal details intact. Keep it in the writer's casual Reddit voice. Output plain prose only, no commentary."
_SYSTEMS = "You are a meticulous human copy editor. Output plain prose only, no commentary."


def load(name: str):
    path = PRIVATE / name
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("{")]


def used_source_ids() -> set[str]:
    return {r.get("source_id") for r in load("polished_v2.jsonl")} | {r.get("source_id") for r in load("polished_v2b.jsonl")}


def hybrid_source_ids() -> set[str]:
    return {r.get("human_source_id") for r in load("hybrids_holdout_v2.jsonl")}


def main() -> None:
    humans = [r for r in load("human_v2.jsonl") if r["split"] == "holdout"]
    blocked = used_source_ids() | hybrid_source_ids()
    pool = [r for r in humans if r["id"] not in blocked]
    pool.sort(key=lambda r: r["words"])
    pool = pool[:36]  # hybrids already took the 36 shortest; take the shortest of what remains
    print(f"polish pool: {len(pool)} rows")

    rows = load("polished_v2b.jsonl")
    done = {r["source_id"] for r in rows}
    with OUT.open("a", encoding="utf-8") as handle:
        for index, source in enumerate(pool):
            if source["id"] in done:
                continue
            strength = "light" if index % 2 == 0 else "heavy"
            model = "minimax-m3.1-flash:cloud" if (index // 2) % 2 == 0 else "deepseek-v4-pro:cloud"
            prompt = f"{LIGHT if strength == 'light' else HEAVY}\n\nPOST:\n{source['text']}"
            text = ""
            for attempt in range(3):
                try:
                    text = clean(chat(model, _SYSTEMS, prompt, temperature=0.2 if strength == "light" else 0.3))
                    break
                except Exception as error:  # noqa: BLE001
                    print(f"attempt {attempt + 1} failed ({model}): {str(error)[:120]}")
            if not text or looks_rejectable(text) or word_count(text) < 20:
                print(f"skip {source['id']} {strength}: unusable output")
                continue
            row = {
                "id": f"polish2b-{len(rows) + 1:03d}",
                "label": 0,
                "category": "polished",
                "strength": strength,
                "split": "holdout",
                "model": model,
                "subreddit": source["subreddit"],
                "bucket": source["bucket"],
                "words": word_count(text),
                "source_id": source["id"],
                "text": text,
            }
            rows.append(row)
            done.add(source["id"])
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{row['id']} {strength} via {model}: {row['words']}w")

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
    assert_no_leakage([{"id": r["id"], "text": r["text"]} for r in rows], forbidden)
    print(f"total {len(rows)} polished rows -> {OUT}")


if __name__ == "__main__":
    main()
