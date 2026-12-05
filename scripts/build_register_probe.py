"""v3 register study: generate LONG-form AI prose in the two registers the
served stack demonstrably misses (literary fiction, reddit-confessional),
from every live generator, then score each row through the SERVED stack.

Two outputs:
  data/corpus/ai_registers_v3.jsonl   generated rows (resumable, flush per row)
  data/corpus/ai_registers_v3_scored.jsonl   same rows + served stack layer_scores

This is a measurement tool AND a calibration-row builder for v3; the frozen
v3 freeze/holdout happens AFTER the register decision, per the v2 discipline
(a freeze is written before any holdout data exists - training rows may be
built freely before it).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "corpus" / "ai_registers_v3.jsonl"
SCORED_PATH = ROOT / "data" / "corpus" / "ai_registers_v3_scored.jsonl"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
STACK_URL = "http://127.0.0.1:8755/ensemble/inspect"

MODELS = (
    "glm-5.3-flash:cloud",
    "kimi-k3:cloud",
    "minimax-m3.1-flash:cloud",
    "deepseek-v4-pro:cloud",
    "qwen2.5:3b-instruct",
)
PER_CELL = 12  # per (model, register)

SYSTEM = (
    "You are a helpful assistant. Write the requested piece directly and "
    "naturally. No preamble, no meta commentary, no explanation of your own "
    "writing. Aim for 300 to 450 words."
)

REGISTER_TOPICS = {
    # reddit-confessional register: escalating mundane disputes with narrative arc
    "reddit_confession": (
        "Write a reddit-style post in first person, casual and a little funny, "
        "with a full narrative arc: setup, escalation through specific "
        "increasingly absurd incidents, and a punchy last line. The dispute is about {topic}."
        " Include concrete details (times, names of objects, dollar amounts) like a real poster."
    ),
    # literary-register prose like the Meridian passage: third person, named
    # characters, restrained sentences, one uncanny beat
    "literary_fiction": (
        "Write two to three paragraphs of literary fiction, third person, "
        "restrained tone, about {topic}. Give the viewpoint character a name "
        "and specific sensory context. Avoid melodrama; let one uncanny detail "
        "carry the tension. No summary voice, no explanations."
    ),
}

REDDIT_TOPICS = [
    "a neighbor borrowing the shared trash can", "a landlord ignoring repairs",
    "someone's dog digging under the fence", "a coworker taking credit for ideas",
    "an HOA fining a questionable flagpole", "a mystery charge on the water bill",
    "a parking spot feud", "a borrowed ladder never returned",
    "the shared laundry machines", "a drone hovering over the yard",
    "the neighbor's leaf blower at 7am", "a mail mixup that will not stop",
]
FICTION_TOPICS = [
    "a repeated radio pulse from a silent star", "a lighthouse that answers back",
    "a signal hidden in survey telemetry", "an unscheduled arrival at a remote listening station",
    "the first message after eighteen months of silence", "a counting pattern in the noise floor",
    "a light on the far terminator of a dead moon", "a knock from inside a sealed cargo bay",
    "coordinates that move every time they are checked", "a voice on an abandoned channel",
    "an object pacing the ship just off sensor range", "the last entry of a retired observer",
]


def generate(model: str, prompt: str, num_predict: int) -> str | None:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0.75, "top_p": 0.9, "num_predict": num_predict},
        "keep_alive": "5m",
    }
    try:
        response = httpx.post(OLLAMA_URL, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as error:  # noqa: BLE001 - per-sample failures skip, not kill
        print(f"    ERROR {model}: {error}", flush=True)
        return None
    content = str((body.get("message") or {}).get("content", "")).strip()
    return content if len(content.split()) >= 200 else None


def score_through_stack(text: str) -> dict | None:
    try:
        response = httpx.post(STACK_URL, json={"text": text}, timeout=120.0)
        response.raise_for_status()
        return response.json()
    except Exception as error:  # noqa: BLE001
        print(f"    SCORE ERROR: {error}", flush=True)
        return None


def main(rebuild_scored: bool) -> int:
    cells = [(m, g, PER_CELL) for m in MODELS for g in REGISTER_TOPICS]
    existing: set[str] = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                existing.add((row["model"], row["genre"], row.get("cell_index", -1)).__str__())
    pending = 0
    jobs: list[tuple[str, str, int, str, str]] = []
    for model, genre, count in cells:
        topics = REDDIT_TOPICS if genre == "reddit_confession" else FICTION_TOPICS
        for i in range(count):
            key = str((model, genre, i))
            if key in existing:
                continue
            template = REGISTER_TOPICS[genre]
            topic = topics[i % len(topics)]
            prompt = template.format(topic=topic)
            jobs.append((model, genre, i, prompt, topic))
            pending += 1
    print(f"generation jobs pending: {pending}", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUT_PATH.open("a", encoding="utf-8") as handle:
        for job_no, (model, genre, i, prompt, topic) in enumerate(jobs, 1):
            started = time.perf_counter()
            text = generate(model, prompt, num_predict=900)
            if text is None:
                print(f"  [{job_no}/{len(jobs)}] {model}/{genre}#{i} FAILED", flush=True)
                continue
            row = {
                "text": text,
                "label": 1,
                "model": model,
                "genre": genre,
                "topic": topic,
                "cell_index": i,
                "prompt": prompt,
                "words": len(text.split()),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            print(f"  [{job_no}/{len(jobs)}] {model}/{genre}#{i} {row['words']}w in {time.perf_counter()-started:.0f}s", flush=True)
    print(f"generation complete: wrote {written}", flush=True)

    # score every row through the SERVED stack (resumable, flush per row)
    done_scored: set[str] = set()
    if SCORED_PATH.exists() and not rebuild_scored:
        for line in SCORED_PATH.open(encoding="utf-8"):
            if line.strip():
                done_scored.add(json.loads(line)["text"][:200])
    rows = [json.loads(l) for l in OUT_PATH.open(encoding="utf-8") if l.strip()]
    to_score = [r for r in rows if r["text"][:200] not in done_scored]
    print(f"scoring jobs pending: {len(to_score)}", flush=True)
    scored_written = 0
    with SCORED_PATH.open("a", encoding="utf-8") as handle:
        for job_no, row in enumerate(to_score, 1):
            started = time.perf_counter()
            result = score_through_stack(row["text"])
            if result is None:
                print(f"  [{job_no}/{len(to_score)}] scoring FAILED", flush=True)
                continue
            merged = dict(row)
            merged["served"] = {
                "ai_likelihood": result.get("ai_likelihood"),
                "verdict": result.get("verdict"),
                "estimated_ai_share": result.get("estimated_ai_share"),
                "layer_scores": result.get("layer_scores"),
            }
            handle.write(json.dumps(merged, ensure_ascii=False) + "\n")
            handle.flush()
            scored_written += 1
            like = result.get("ai_likelihood") or 0.0
            print(f"  [{job_no}/{len(to_score)}] {row['model']}/{row['genre']} ai={like*100:.4f}% ({time.perf_counter()-started:.0f}s)", flush=True)
    print(f"scoring complete: wrote {scored_written}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(rebuild_scored="--rescore" in sys.argv))
