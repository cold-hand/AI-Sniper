"""AI-polish the 60 held-out human posts (label 0, allowed by the rule).

Two strengths (light = grammar/spelling only; heavy = clarity rewrite keeping
meaning and personal details) with at least 2 models (FROZEN.json generator
set). Sources are data/heldout/private/polish_source_pool.jsonl (disjoint from
the main human slice). Writes data/heldout/private/polished_posts.jsonl.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.corpus_filters import word_count
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index

PRIVATE = ROOT / "data/heldout/private"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

PROMPTS = {
    "light": (
        "Fix only grammar, spelling and punctuation in this Reddit post. Keep "
        "every sentence, word choice, personal detail and casual tone exactly "
        "as written. Return ONLY the edited text, nothing else."
    ),
    "heavy": (
        "Rewrite this Reddit post for clarity and flow while keeping the exact "
        "meaning, the first-person voice, and ALL personal details, names of "
        "places and relationships intact. Do not add new content. Return ONLY "
        "the rewritten text, nothing else."
    ),
}

_STRENGTH_MODELS = {
    "light": ["minimax-m3.1-flash:cloud", "deepseek-v4-pro:cloud"],
    "heavy": ["deepseek-v4-pro:cloud", "minimax-m3.1-flash:cloud"],
}


def chat(model: str, system: str, user: str, timeout: float = 180.0) -> str:
    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_ctx": 8192},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return str(response.json()["message"]["content"])


_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "<" + "/" + "think" + ">"

_THINK_RE = re.compile(re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE), re.DOTALL)


def clean(raw: str) -> str:
    return _THINK_RE.sub("", raw).strip().strip('"')


def main() -> None:
    rng = random.Random(246810)
    pool = [json.loads(line) for line in (PRIVATE / "polish_source_pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict] = []
    for index, source in enumerate(pool):
        # Alternate both models across sources; the heavy list is reversed so
        # each model also covers the other strength.
        light_model = _STRENGTH_MODELS["light"][index % 2]
        heavy_model = _STRENGTH_MODELS["heavy"][index % 2]
        for strength in ("light", "heavy"):
            model = light_model if strength == "light" else heavy_model
            post = str(source["text"])
            system = "You are a meticulous human copy editor. Output plain prose only, no commentary."
            raw = chat(model, system, f"{PROMPTS[strength]}\n\nPOST:\n{post}")
            text = clean(raw)
            if word_count(text) < max(15, int(source["words"] * 0.4)):
                retry = chat(model, system, f"{PROMPTS[strength]}\n\nPOST:\n{post}")
                text = clean(retry)
            rows.append(
                {
                    "id": f"{strength}-{index + 1:03d}",
                    "label": 0,
                    "category": "polished",
                    "strength": strength,
                    "model": model,
                    "subreddit": source["subreddit"],
                    "bucket": source["bucket"],
                    "words": word_count(text),
                    "source_post_id": source["id"],
                    "text": text,
                }
            )
            print(f"{strength}-{index + 1:03d} via {model}: {rows[-1]['words']}w")

    forbidden = build_forbidden_index(
        [ROOT / p for p in (
            "data/calibration.jsonl",
            "data/calibration_layer4.jsonl",
            "data/corpus/human_pre2018.jsonl",
            "data/corpus/ai_generated.jsonl",
            "data/heldout/heldout_layer4.jsonl",
        )]
    )
    assert_no_leakage([{"id": row["id"], "text": row["text"]} for row in rows], forbidden)

    (PRIVATE / "polished_posts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} polished posts -> {PRIVATE / 'polished_posts.jsonl'}")


if __name__ == "__main__":
    main()
