"""Generate AI calibration samples across multiple models (local + cloud).

Writes data/corpus/ai_generated.jsonl rows of
``{"text", "label": 1, "model", "prompt"}``. 143 new samples add to the 7
existing AI rows in the anchor set for a 150/150 class balance.

Resumable: completed (model, index) pairs are skipped on re-run.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "corpus" / "ai_generated.jsonl"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# (model, target_count) - 143 total to complement the 7 anchor AI samples.
PLAN: list[tuple[str, int]] = [
    ("qwen2.5:3b-instruct", 30),
    ("llama3.2:3b", 29),
    ("glm-4.7-flash", 28),
    ("glm-5.3-flash:cloud", 28),
    ("deepseek-v4-flash:cloud", 28),
]
# Replacements for models that die at runtime (410-retired / 500-broken);
# all reasoning-capable, so requests carry "think": false and thinking is
# stripped defensively.
FALLBACK_MODELS: tuple[str, ...] = (
    "kimi-k3:cloud",
    "minimax-m3.1-flash:cloud",
    "deepseek-v4-pro:cloud",
    "kimi-k2.7-code:cloud",
)

SYSTEM = (
    "You are a helpful assistant. Write the requested piece directly and "
    "naturally. No preamble, no meta commentary, no explanation of your own "
    "writing."
)

# (genre, template) - topics get rotated in independently for diversity.
TEMPLATES: list[tuple[str, str]] = [
    ("blog", "Write a blog post about {topic}. Casual but coherent tone."),
    ("story", "Write a short narrative story (2-3 paragraphs) involving {topic}."),
    ("review", "Write a product review of {topic}. Mention pros and cons."),
    ("email", "Write an email to a colleague about scheduling {topic}."),
    ("explainer", "Write a clear explanation of how {topic} works for a general audience."),
    ("opinion", "Write a short opinion piece arguing that {topic} deserves more attention."),
    ("travel", "Write a travel guide paragraph about visiting {topic}."),
    ("news", "Write a news-style summary about recent developments in {topic}."),
    ("essay", "Write the opening of an essay discussing {topic} in modern life."),
    ("reddit", "Write a casual forum post asking for advice about {topic}."),
    ("dialogue", "Write a short dialogue between two friends discussing {topic}."),
    ("description", "Write an evocative descriptive passage about {topic}."),
    ("persuasive", "Write a persuasive paragraph encouraging people to try {topic}."),
    ("listicle", "Write a short intro paragraph for a listicle titled '5 things nobody tells you about {topic}'."),
    ("memo", "Write a workplace memo announcing a new policy on {topic}."),
    ("speech", "Write a short motivational speech touching on {topic}."),
    ("diary", "Write a diary entry from someone whose day revolved around {topic}."),
    ("faq", "Write an FAQ-style answer explaining whether {topic} is worth it."),
    ("history", "Write a brief historical overview of {topic}."),
    ("tutorial", "Write step-by-step style instructions (as prose) for getting started with {topic}."),
    ("fiction", "Write a science fiction scene where a character encounters {topic}."),
    ("complaint", "Write a polite complaint message about a broken {topic}."),
    ("recommend", "Write a recommendation for someone choosing {topic}."),
    ("summary", "Summarize the key ideas around {topic} in flowing prose."),
    ("profile", "Write a short profile piece about a person famous in {topic}."),
]

TOPICS: list[str] = [
    "remote work", "electric vehicles", "sourdough baking", "learning guitar",
    "urban cycling", "home espresso", "trail running", "open source software",
    "renewable energy", "board games", "house plants", "amateur astronomy",
    "meal prepping", "meditation apps", "video editing", "3d printing",
    "community gardening", "vinyl records", "rock climbing", "language learning",
    "personal finance", "photography", "podcasts", "electric guitars",
    "standup paddleboarding", "machine learning", "hiking", "cooking at home",
    "smart home gadgets", "public transit", "rescue dogs", "science fiction novels",
    "coffee roasting", "birdwatching", "chess openings", "car maintenance",
]


# Assembled from pieces so the literal XML-ish tag never appears in source.
_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "<" + "/" + "think" + ">"
_THINK_BLOCK = re.compile(re.escape(_THINK_OPEN) + ".*?" + re.escape(_THINK_CLOSE), re.DOTALL | re.IGNORECASE)
_THINK_TAG = re.compile(re.escape(_THINK_OPEN) + "|" + re.escape(_THINK_CLOSE), re.IGNORECASE)


def think_stripped(text: str) -> str:
    text = _THINK_BLOCK.sub(" ", text)
    text = _THINK_TAG.sub(" ", text)
    return text.strip()


def generate(model: str, prompt: str) -> str | None:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0.75, "top_p": 0.9, "num_predict": 480},
        "keep_alive": "15m",
    }
    try:
        response = httpx.post(OLLAMA_URL, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as error:  # noqa: BLE001 - per-sample failures skip, not kill
        print(f"    ERROR {model}: {error}", flush=True)
        return None
    message = body.get("message") or {}
    content = think_stripped(str(message.get("content", "")))
    words = len(content.split())
    return content if words >= 35 else None


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_counts: dict[str, int] = {}
    if OUT_PATH.exists():
        with OUT_PATH.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                model = row.get("model")
                if isinstance(model, str):
                    existing_counts[model] = existing_counts.get(model, 0) + 1
    existing_total = sum(existing_counts.values())
    print(f"resuming per model: {existing_counts}", flush=True)

    written = 0
    # Models dead at runtime: glm-4.7-flash 500s in Ollama, deepseek-v4-flash
    # is 410-retired upstream. Their deficits go to the working models.
    DEAD_MODELS = ("glm-4.7-flash", "deepseek-v4-flash:cloud")
    working: list[tuple[str, int]] = []
    skip_report: list[str] = []
    for plan_index, (model, target_count) in enumerate(PLAN):
        remaining = max(0, target_count - existing_counts.get(model, 0))
        if existing_counts.get(model, 0) >= target_count:
            print(f"model already complete: {model} ({existing_counts[model]})", flush=True)
            continue
        if any(dead in model for dead in DEAD_MODELS):
            skip_report.append(f"{model}: known 500s - redistributing {remaining}")
            continue
        working.append((model, remaining, plan_index))
    # spread redistributed deficits across the working models
    redistributed = sum(int(r.split("redistributing ")[1]) for r in skip_report) if skip_report else 0
    if redistributed and working:
        per_model = redistributed // len(working)
        extras = redistributed - per_model * len(working)
        working = [
            (model, remaining + per_model + (1 if i < extras else 0), plan_index)
            for i, (model, remaining, plan_index) in enumerate(working)
        ]
    for note in skip_report:
        print(f"  {note}", flush=True)

    with OUT_PATH.open("a", encoding="utf-8") as handle:
        for model, needed, _plan_index in working:
            if needed <= 0:
                continue
            done_for_model = 0
            consecutive_failures = 0
            started = time.perf_counter()
            index = 0
            while done_for_model < needed and consecutive_failures < needed * 3 + 6:
                template_genre, template = TEMPLATES[index % len(TEMPLATES)]
                topic = TOPICS[(index * 7 + done_for_model) % len(TOPICS)]
                prompt = template.format(topic=topic)
                index += 1
                text = generate(model, prompt)
                if text is None:
                    consecutive_failures += 1
                    continue
                consecutive_failures = 0
                handle.write(
                    json.dumps(
                        {"text": text, "label": 1, "model": model, "genre": template_genre, "prompt": prompt},
                        ensure_ascii=False,
                    )
                    + "\n",
                )
                handle.flush()
                done_for_model += 1
                written += 1
                if done_for_model % 5 == 0:
                    print(f"  {model}: {done_for_model}/{needed} ({time.perf_counter() - started:.0f}s)", flush=True)
            print(f"model phase done: {model} -> {done_for_model}/{needed} ({time.perf_counter() - started:.0f}s)", flush=True)

        # Top-up with live fallbacks (reasoning clouds, think disabled) until
        # the fresh-sample target is met.
        total_fresh_target = sum(n for _m, n in PLAN)
        shortfall = total_fresh_target - (existing_total + written)
        for fallback in FALLBACK_MODELS:
            if shortfall <= 0:
                break
            done_fallback = 0
            failures = 0
            index = 0
            print(f"fallback top-up with {fallback} (need {shortfall})", flush=True)
            while shortfall > 0 and failures < 8:
                template_genre, template = TEMPLATES[index % len(TEMPLATES)]
                topic = TOPICS[(index * 13 + index) % len(TOPICS)]
                prompt = template.format(topic=topic)
                index += 1
                text = generate(fallback, prompt)
                if text is None:
                    failures += 1
                    continue
                failures = 0
                handle.write(
                    json.dumps(
                        {"text": text, "label": 1, "model": fallback, "genre": template_genre, "prompt": prompt},
                        ensure_ascii=False,
                    )
                    + "\n",
                )
                handle.flush()
                done_fallback += 1
                written += 1
                shortfall -= 1
            print(f"fallback done: {fallback} -> {done_fallback}", flush=True)
    with OUT_PATH.open(encoding="utf-8") as handle:
        total = sum(1 for line in handle if line.strip())
    print(f"written {written} new samples; corpus total {total} -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
