"""Generate fully-AI posts (label 1) with models NOT used in calibration.

Models (FROZEN.json; via the project's configured Ollama service because no
external API keys exist): glm-4.7-flash, deepseek-v4-flash:cloud,
minimax-m3.1-flash:cloud (fallbacks: deepseek-v4-pro:cloud, qwen3.8:27b).

Topics are drawn ONLY from the human slice's subreddit spread (topic only,
never copies human text). Writes data/heldout/private/ai_posts.jsonl and
data/heldout/private/ai_generation_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.corpus_filters import LENGTH_BUCKETS, looks_rejectable, word_count
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index

PRIVATE = ROOT / "data/heldout/private"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

MODELS = ["minimax-m3.1-flash:cloud", "deepseek-v4-pro:cloud", "kimi-k2.7-code:cloud"]
MODEL_FALLBACKS = {
    "minimax-m3.1-flash:cloud": [],
    "deepseek-v4-pro:cloud": [],
    "kimi-k2.7-code:cloud": [],
}
_ANY_MODEL_FALLBACK = "minimax-m3.1-flash:cloud"
TARGETS = {bucket: 50 for bucket in LENGTH_BUCKETS}

_WORD_RANGES = {
    "under-100": "60-90 words total",
    "100-300": "120-280 words total",
    "over-300": "300-450 words total",
}

_STYLES = {
    "authentic-user": (
        "Sound like a real Reddit user: casual voice, contractions, short paragraphs, "
        "maybe a parenthetical aside. Absolutely no headings, bullet points or markdown."
    ),
    "casual": "Casual and conversational, like chatting to the subreddit. No headings or bullets.",
    "story": "First-person story-like post with a small arc and a concrete ending. No headings or bullets.",
    "detailed": "Thought-out and detailed, but still written like a person typing a long comment. No headings or bullets.",
    "short": "Short and punchy, like a quick late-night post. No headings or bullets.",
}

_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "<" + "/" + "think" + ">"
_THINK_RE = re.compile(re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE), re.DOTALL)
_AI_TELL = re.compile(r"\b(as an ai|i'?m an ai|language model|i cannot)\b", re.IGNORECASE)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text)


def chat(model: str, system: str, user: str, temperature: float, timeout: float = 180.0) -> str:
    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return str(response.json()["message"]["content"])


def build_prompt(rng: random.Random, subreddit: str, bucket: str) -> tuple[str, str, str]:
    style = rng.choice(list(_STYLES))
    style_text = _STYLES[style]
    length_text = _WORD_RANGES[bucket]
    system = (
        "You are an ordinary Reddit user posting in r/" + subreddit + ". "
        "Write plain prose only. Never say you are an AI. Never use headings, "
        "lists or markdown. Do not ask follow-up questions at the end."
    )
    seeds = [
        "Write your post for r/" + subreddit + " about something on your mind there. " + style_text + " " + length_text + ".",
        "Write a post for r/" + subreddit + ": an everyday situation, an opinion, or a story from your life. " + style_text + " " + length_text + ".",
        "Sound like a genuine Reddit user in r/" + subreddit + " sharing something with the community. " + style_text + " " + length_text + ".",
    ]
    return style, system, rng.choice(seeds)


def acceptable(text: str) -> str | None:
    """Return a rejection reason or None."""
    stripped = strip_think(text).strip().strip('"')
    if word_count(stripped) < 25:
        return "too-short"
    if _AI_TELL.search(stripped):
        return "ai-tell"
    if looks_rejectable(stripped):
        return looks_rejectable(stripped)
    if stripped.lower().startswith(("sure", "okay", "certainly", "here is", "here's")):
        stripped = stripped.split("\n", 1)[-1].strip() if "\n" in stripped else stripped
    return None


def generate_bucket_rows(
    client_model: str, bucket: str, needed: int, rng: random.Random, subreddits: list[str], log: list[dict]
) -> list[dict]:
    rows: list[dict] = []
    attempts = 0
    while len(rows) < needed and attempts < needed * 6:
        attempts += 1
        subreddit = rng.choice(subreddits)
        style, system, user = build_prompt(rng, subreddit, bucket)
        model = client_model if attempts % 3 != 0 or not MODEL_FALLBACKS[client_model] else MODEL_FALLBACKS[client_model][0]
        if attempts % 6 == 5:
            model = _ANY_MODEL_FALLBACK
        try:
            raw = chat(model, system, user, temperature=round(rng.uniform(0.7, 1.1), 2))
        except httpx.HTTPError as error:
            log.append({"error": f"{model}: {error}", "attempts": attempts})
            print(f"  http error from {model}: {error}")
            time.sleep(5)
            continue
        text = strip_think(raw).strip().strip('"')
        reason = acceptable(text)
        if reason:
            log.append({"model": model, "reason": reason, "preview": text[:120]})
            continue
        if text.lower().startswith(("sure", "okay!", "okay,", "certainly")):
            text = text.split("\n", 1)[-1].strip()
            reason = acceptable(text)
            if reason:
                log.append({"model": model, "reason": reason, "preview": text[:120]})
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
        if len(rows) % 10 == 0:
            print(f"  {client_model} {bucket}: {len(rows)}/{needed}")
    if len(rows) < needed:
        raise SystemExit(f"generation exhausted for {client_model}/{bucket}: {len(rows)}/{needed}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-model", type=int, default=50)
    args = parser.parse_args()

    rng = random.Random(97531)
    topics = json.loads((PRIVATE / "topic_list.json").read_text(encoding="utf-8"))
    human_rows = [json.loads(line) for line in (PRIVATE / "human_posts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    buckets_seen = {row["bucket"] for row in human_rows}
    print(f"topics: {len(topics)} subreddits; human bucket spread: {sorted(buckets_seen)}")

    log: list[dict] = []
    rows: list[dict] = []
    for model_index, model in enumerate(MODELS):
        for bucket in LENGTH_BUCKETS:
            first_two = args.per_model // len(LENGTH_BUCKETS)
            if bucket == LENGTH_BUCKETS[-1]:
                per_bucket = args.per_model - 2 * first_two
            else:
                per_bucket = first_two
            rows.extend(generate_bucket_rows(model, bucket, per_bucket, rng, topics, log))
            print(f"{model} {bucket}: done")

    # Dedupe by exact text (rare, but possible) and keep the spec's counts.
    seen: set[str] = set()
    unique_rows = []
    for row in rows:
        fingerprint = " ".join(row["text"].lower().split())
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique_rows.append(row)
    print(f"generated {len(rows)}, deduped to {len(unique_rows)}")

    forbidden = build_forbidden_index(
        [ROOT / p for p in (
            "data/calibration.jsonl",
            "data/calibration_layer4.jsonl",
            "data/corpus/human_pre2018.jsonl",
            "data/corpus/ai_generated.jsonl",
            "data/heldout/heldout_layer4.jsonl",
            "data/comparison/comparison_samples.json",
            "data/comparison/hybrid_samples.json",
        )]
    )
    assert_no_leakage([{"id": index, "text": row["text"]} for index, row in enumerate(unique_rows)], forbidden)

    final = unique_rows[: args.per_model * len(MODELS)]
    out = []
    for index, row in enumerate(final, start=1):
        out.append({"id": f"ai-{index:03d}", "label": 1, "category": "ai", **row})
    (PRIVATE / "ai_posts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    (PRIVATE / "ai_generation_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    print(f"wrote {len(out)} ai posts -> {PRIVATE / 'ai_posts.jsonl'}; log entries: {len(log)}")


if __name__ == "__main__":
    main()
