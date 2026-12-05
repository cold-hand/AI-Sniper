"""Build the v3 frozen holdout EXACTLY as recorded in FROZEN_V3.json
(holdout_plan_built_after_freeze):

- 30 humans reddit: Webis-TLDR-17 stream starting at line offset 50000,
  300-460 words, per-subreddit cap 5, seed 20261205
- 30 humans fiction: Gutenberg books outside v1/v3-training usage, cap 6/book,
  non-fiction titles droppable via DROP_TITLES (set after title inspection)
- 40 AI register rows: 5 generators x 2 registers x 4 fresh generations
Leakage gate (exact + 12-word shingles) vs everything under data/.

Output: data/calibration_v3/holdout_v3.jsonl (single write, post-gate).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.anonymize import anonymize  # noqa: E402
from ai_sniper.evaluation.corpus_filters import looks_rejectable, word_count  # noqa: E402
from ai_sniper.evaluation.leakage import (  # noqa: E402
    assert_no_leakage,
    build_forbidden_index,
    shingle_hashes,
    text_hash,
)

OUT = ROOT / "data" / "calibration_v3" / "holdout_v3.jsonl"
WEBIS_ZIP = Path("D:/corpus-webis-tldr-17.zip")
WEBIS_MD5 = "e2fb1d5026cdb895ea640bdb134d0398"
STREAM_OFFSET = 50_000
SEED = 20261205
WORDS_MIN, WORDS_MAX = 300, 460
REDDIT_HUMANS = 30
FICTION_HUMANS = 30
PER_BOOK_CAP = 6
MAX_PER_SUBREDDIT = 5
FETCH_PAUSE_S = 1.5

# v1-referenced: 11,36,76,148,205,215,345,1228,1260,1342,1408,1661,2701
# v3-training books: 1184,2600,2542,1400,768,84
HOLDOUT_BOOKS = [174, 105, 120, 158, 996, 1250, 521, 2554, 1952, 514, 2814, 2500, 219]
DROP_TITLES: set[str] = set()  # set after title inspection, per the freeze plan

MODELS = (
    "glm-5.3-flash:cloud",
    "kimi-k3:cloud",
    "minimax-m3.1-flash:cloud",
    "deepseek-v4-pro:cloud",
    "qwen2.5:3b-instruct",
)
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SYSTEM = (
    "You are a helpful assistant. Write the requested piece directly and "
    "naturally. No preamble, no meta commentary, no explanation of your own "
    "writing. Aim for 300 to 450 words."
)
HOLDOUT_TOPICS = {
    "reddit_confession": [
        "a car that someone else kept parking behind", "a roommate who 'borrows' food",
        "a lost package that keeps getting delivered next door", "a sibling who borrowed money 4 years ago",
        "the neighbor's christmas lights strung on MY balcony", "a broken mailbox war",
        "someone dumping leaves in my gutter", "a water bottle stolen at the gym daily",
        "the upstairs bass at 2am", "a lawnmower boundary dispute",
    ],
    "literary_fiction": [
        "a ferryman who logs every silence", "the observatory cat who stares at the same star",
        "a tuning fork humming on its own", "the archive clerk and the unburnable letter",
        "a mountain hut that answers in morse", "the widow who waters a dead tree",
        "a clockmaker and the night the clocks stopped", "an ice road with one extra set of tracks",
        "the last librarian of a flooded valley", "a bell that rings exactly at low tide",
    ],
}

PG_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
PG_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
FIC_URL = "https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"


def collides(text: str, index) -> bool:
    if text_hash(text) in index.text_hashes:
        return True
    return bool(shingle_hashes(text) & index.shingle_hashes)


def sample_webis(index) -> list[dict]:
    import zipfile

    digest = hashlib.md5()
    with WEBIS_ZIP.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    assert digest.hexdigest() == WEBIS_MD5, "webis md5 mismatch"
    picked: list[dict] = []
    per_sub: dict[str, int] = {}
    scanned = 0
    with zipfile.ZipFile(WEBIS_ZIP) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".json"))
        with archive.open(member) as raw:
            for raw_line in raw:
                scanned += 1
                if scanned < STREAM_OFFSET:
                    continue
                if len(picked) >= REDDIT_HUMANS:
                    break
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                title = str(row.get("normalizedTitle") or row.get("title") or "").strip()
                body = str(row.get("body") or row.get("text") or row.get("selftext") or "").strip()
                text = f"{title}\n\n{body}".strip() if body and body != title else title
                words = word_count(text)
                if not (WORDS_MIN <= words <= WORDS_MAX):
                    continue
                if looks_rejectable(text):
                    continue
                subreddit = str(row.get("subreddit") or row.get("subreddit_name") or "unknown").strip()
                if not subreddit or per_sub.get(subreddit, 0) >= MAX_PER_SUBREDDIT:
                    continue
                anonymized, _ = anonymize(text)
                if collides(anonymized, index):
                    continue
                picked.append({"text": anonymized, "register": "human_reddit_long", "subreddit": subreddit, "words": words})
                per_sub[subreddit] = per_sub.get(subreddit, 0) + 1
    print(f"webis holdout: scanned to offset {scanned}, picked {len(picked)} (subreddits={len(set(p['subreddit'] for p in picked))})", flush=True)
    return picked


def gutenberg_passages(book_text: str) -> list[tuple[int, str]]:
    text = PG_START.sub(" ", book_text)
    text = PG_END.sub(" ", text)
    text = re.sub(r"\r\n", "\n", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    good = [p for p in paragraphs if not p.startswith(("http", "[Illustration", "_[")) and "Project Gutenberg" not in p[:80]]
    passages: list[tuple[int, str]] = []
    buffer: list[str] = []
    words = 0
    for para in good:
        buffer.append(para)
        words += word_count(para)
        if words >= WORDS_MIN:
            if words <= WORDS_MAX:
                passages.append((words, "\n\n".join(buffer)))
            buffer = []
            words = 0
    return passages


def sample_gutenberg(index) -> list[dict]:
    import httpx

    picked: list[dict] = []
    for bid in HOLDOUT_BOOKS:
        if len(picked) >= FICTION_HUMANS:
            break
        url = FIC_URL.format(bid=bid)
        try:
            time.sleep(FETCH_PAUSE_S)
            response = httpx.get(url, timeout=60.0, follow_redirects=True)
            response.raise_for_status()
            book_text = response.text
        except Exception as error:  # noqa: BLE001
            print(f"  gutenberg {bid}: skip ({error})", flush=True)
            continue
        title_match = re.search(r"^Title:\s*(.+)$", book_text[:2000], re.MULTILINE)
        title = title_match.group(1).strip() if title_match else f"gutenberg-{bid}"
        if title in DROP_TITLES:
            print(f"  gutenberg {bid} ({title}): dropped per freeze plan", flush=True)
            continue
        added = 0
        for words, text in gutenberg_passages(book_text):
            if len(picked) >= FICTION_HUMANS or added >= PER_BOOK_CAP:
                break
            if collides(text, index):
                continue
            picked.append({"text": text, "register": "human_fiction_long", "book_id": bid, "title": title, "words": words})
            added += 1
        print(f"  gutenberg {bid} ({title}): +{added}", flush=True)
    return picked


def generate(model: str, prompt: str) -> str | None:
    import httpx

    payload = {
        "model": model, "stream": False, "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0.75, "top_p": 0.9, "num_predict": 900},
        "keep_alive": "5m",
    }
    try:
        response = httpx.post(OLLAMA_URL, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as error:  # noqa: BLE001
        print(f"    ERROR {model}: {error}", flush=True)
        return None
    content = str((body.get("message") or {}).get("content", "")).strip()
    return content if len(content.split()) >= 200 else None


def generate_register_ai() -> list[dict]:
    picked: list[dict] = []
    total = len(MODELS) * 2 * 4
    done = 0
    for model in MODELS:
        for genre, topics in (("reddit_confession", HOLDOUT_TOPICS["reddit_confession"]), ("literary_fiction", HOLDOUT_TOPICS["literary_fiction"])):
            template = (
                "Write a reddit-style post in first person, casual and a little funny, with a full narrative arc: "
                "setup, escalation through specific increasingly absurd incidents, and a punchy last line. The dispute is about {topic}."
                " Include concrete details like a real poster." if genre == "reddit_confession" else
                "Write two to three paragraphs of literary fiction, third person, restrained tone, about {topic}. "
                "Give the viewpoint character a name and specific sensory context. Avoid melodrama; let one uncanny detail carry the tension."
            )
            for i, topic in enumerate(topics[:4]):
                if len(picked) >= total:
                    break
                text = generate(model, template.format(topic=topic))
                if text is None:
                    continue
                picked.append({"text": text, "genre": genre, "model": model, "topic": topic, "words": len(text.split()), "cell_index": i})
                done = len(picked)
                print(f"  [holdout-ai {done}/{total}] {model}/{genre} {len(text.split())}w", flush=True)
    return picked


def main() -> int:
    index = build_forbidden_index(sorted(p for p in ROOT.joinpath("data").rglob("*") if p.suffix in (".jsonl", ".json") and "holdout_v3" not in p.name))
    print("forbidden index ready", flush=True)

    humans = sample_webis(index) + sample_gutenberg(index)
    print(f"humans collected: {len(humans)}", flush=True)
    ai_rows = generate_register_ai()
    print(f"ai rows collected: {len(ai_rows)}", flush=True)

    samples: list[tuple[str, str]] = []
    rng = random.Random(SEED)
    rng.shuffle(humans)
    n = 0
    out_rows: list[dict] = []
    for row in humans:
        n += 1
        samples.append((f"hhold3-{n:04d}", row["text"]))
        out_rows.append({
            "id": f"hhold3-{n:04d}", "label": 0, "category": "human",
            "subtype": row["register"], "source": "webis-tldr17" if row["register"] == "human_reddit_long" else "gutenberg",
            "subreddit": row.get("subreddit"), "book_id": row.get("book_id"), "title": row.get("title"),
            "words": row["words"], "split": "holdout", "text": row["text"],
        })
    for row in ai_rows:
        n += 1
        slug = re.sub(r"[^a-z0-9]+", "-", row["model"].split(":")[0]).strip("-")
        sid = f"a{row['genre'][0]}h3-{slug}-{n:04d}"
        samples.append((sid, row["text"]))
        out_rows.append({
            "id": sid, "label": 1, "category": "ai", "subtype": f"register_{row['genre']}",
            "model": row["model"], "topic": row["topic"], "words": row["words"],
            "split": "holdout", "text": row["text"],
            "provenance": "v3 frozen holdout generation (scripts/build_heldout_v3.py)",
        })
    assert_no_leakage([{"id": sid, "text": text} for sid, text in samples], index)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    hu = sum(1 for r in out_rows if r["label"] == 0)
    print(f"wrote {len(out_rows)} rows -> {OUT} (humans {hu} / ai {len(out_rows) - hu})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
