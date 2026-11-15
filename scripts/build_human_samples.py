"""Build pre-2018 human calibration samples with verifiable provenance.

Two sources, both provably LLM-free:

1. Project Gutenberg public-domain passages (downloaded now from their plain
   text editions; sliced deterministically by fixed RNG seeds).
2. English Wikipedia article revisions from just BEFORE 2018-01-01
   (rvstart=2017-12-31T23:59:59Z) - the text genuinely existed pre-2018.

Output: data/corpus/human_pre2018.jsonl rows of
``{"text", "label": 0, "source", "title", "url"}``.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "corpus" / "human_pre2018.jsonl"
TARGET = 150
PER_BOOK = 8
UA = {"User-Agent": "AI-Sniper-calibration/0.1 (local research; contact: erica)"}

# (gutenberg_id, title, genre)
BOOKS: list[tuple[int, str, str]] = [
    (1342, "Pride and Prejudice", "fiction"),
    (2701, "Moby Dick", "fiction"),
    (1260, "Jane Eyre", "fiction"),
    (345, "Dracula", "gothic"),
    (1661, "The Adventures of Sherlock Holmes", "detective"),
    (76, "Adventures of Huckleberry Finn", "humor"),
    (36, "The War of the Worlds", "scifi"),
    (11, "Alice's Adventures in Wonderland", "children"),
    (215, "The Call of the Wild", "adventure"),
    (1228, "On the Origin of Species", "science"),
    (205, "Walden", "essays"),
    (148, "The Autobiography of Benjamin Franklin", "memoir"),
    (1408, "The Federalist Papers", "politics"),
    (4200, "The Diary of Samuel Pepys", "diary"),
    (43, "The Strange Case of Dr. Jekyll and Mr. Hyde", "gothic"),
    (84, "Frankenstein", "gothic"),
    (174, "The Picture of Dorian Gray", "fiction"),
    (219, "Heart of Darkness", "fiction"),
    (2600, "War and Peace", "fiction"),
    (1400, "Great Expectations", "fiction"),
    (996, "Don Quixote", "satire"),
    (46, "A Christmas Carol", "fiction"),
    (58, "Treasure Island", "adventure"),
    (74, "The Adventures of Tom Sawyer", "humor"),
]

WIKI_TITLES: list[str] = [
    "Science", "History", "Mathematics", "Physics", "Chemistry", "Biology",
    "Geology", "Eclipse", "Solar System", "Photosynthesis", "Gravity", "Evolution",
    "DNA", "Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin",
    "Roman Empire", "French Revolution", "Renaissance", "Industrial Revolution",
    "Second World War", "Cold War", "Byzantine Empire", "Ancient Egypt",
    "Silk Road", "Great Wall of China", "Paris", "London", "New York City",
    "Venice", "Amazon rainforest", "Mount Everest", "Alps", "Sahara",
    "Pacific Ocean", "Coffee", "Tea", "Chocolate", "Jazz", "Opera", "Piano",
    "Violin", "Photography", "Cinema", "Printing press", "Bicycle", "Sailing",
    "Chess", "Origami", "Bread", "Wine",
]


def fetch(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def gutenberg_body(raw: str) -> str:
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.IGNORECASE)
    if start and end:
        return raw[start.end():end.start()]
    return raw


def book_passages(book_id: int, title: str, genre: str, count: int) -> list[dict]:
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    try:
        raw = fetch(url, timeout=90.0).decode("utf-8", errors="replace")
    except Exception as error:  # noqa: BLE001 - one bad book must not kill the batch
        print(f"  SKIP {title} ({book_id}): {error}", flush=True)
        return []
    body = gutenberg_body(raw)
    paragraphs = [p.strip().replace("\r", "") for p in re.split(r"\n\s*\n", body)]
    paragraphs = [p for p in paragraphs if 35 <= len(p.split()) <= 320 and not p.startswith("[")]
    if len(paragraphs) < 12:
        print(f"  SKIP {title}: only {len(paragraphs)} usable paragraphs", flush=True)
        return []
    rng = random.Random(book_id * 7919)
    passages: list[dict] = []
    used: set[int] = set()
    guard = 0
    while len(passages) < count and guard < count * 20:
        guard += 1
        start = rng.randrange(0, len(paragraphs) - 3)
        if start in used:
            continue
        merge = rng.choice((1, 2, 3))
        chunk = "\n\n".join(paragraphs[start : start + merge])
        words = len(chunk.split())
        if not (70 <= words <= 230):
            continue
        used.add(start)
        clean = " ".join(chunk.split())
        passages.append(
            {
                "text": clean,
                "label": 0,
                "source": "gutenberg",
                "title": title,
                "genre": genre,
                "url": url,
            }
        )
    return passages


def strip_wikitext(text: str) -> str:
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)  # two passes for common nesting
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"\[\[([^|\]]*)\|([^\]]*)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"'{2,3}", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def wiki_intro_pre2018(title: str, attempts: int = 4) -> dict | None:
    api = (
        "https://en.wikipedia.org/w/api.php?action=query&format=json&prop=revisions"
        f"&titles={urllib.request.quote(title)}&rvlimit=1"
        "&rvstart=2017-12-31T23:59:59Z&rvprop=ids|timestamp|content"
    )
    payload = None
    for attempt in range(attempts):
        try:
            payload = json.loads(fetch(api).decode("utf-8"))
            break
        except Exception as error:  # noqa: BLE001
            wait = 2.0 * (attempt + 1)
            print(f"  retry {attempt + 1} for {title} after {error} (sleep {wait:.0f}s)", flush=True)
            time.sleep(wait)
    if payload is None:
        print(f"  SKIP wiki {title}: exhausted retries", flush=True)
        return None
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        revisions = page.get("revisions") or []
        if not revisions:
            return None
        revision = revisions[0]
        wikitext = revision.get("*") or revision.get("content") or ""
        section_split = re.split(r"\n==[^=]", wikitext, maxsplit=1)
        head = section_split[0]
        plain = strip_wikitext(head)
        # keep the lead paragraphs before template junk, min 60 words
        words = plain.split()
        if len(words) < 60:
            return None
        text = " ".join(words[:120])
        return {
            "text": text,
            "label": 0,
            "source": "wikipedia-2017",
            "title": title,
            "revision_ts": revision.get("timestamp"),
            "url": "https://en.wikipedia.org/w/index.php?title=" + urllib.request.quote(title) + "&oldid=" + str(revision.get("revid", "")),
        }
    return None


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    passages: list[dict] = []
    print(f"fetching {len(BOOKS)} Gutenberg books x {PER_BOOK} passages...", flush=True)
    for book_id, title, genre in BOOKS:
        passages.extend(book_passages(book_id, title, genre, PER_BOOK))
        time.sleep(0.3)
    print(f"gutenberg passages: {len(passages)}", flush=True)

    wikis: list[dict] = []
    for title in WIKI_TITLES:
        sample = wiki_intro_pre2018(title)
        if sample:
            wikis.append(sample)
        time.sleep(1.2)  # Wikimedia 429-hardening: >=1s between API calls
    print(f"wikipedia pre-2018 intros: {len(wikis)}", flush=True)

    # Interleave deterministically so both registers are represented early.
    merged: list[dict] = []
    for index in range(max(len(passages), len(wikis))):
        if index < len(passages):
            merged.append(passages[index])
        if index < len(wikis):
            merged.append(wikis[index])
        if len(merged) >= TARGET:
            break
    merged = merged[:TARGET]

    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"written {len(merged)} human samples -> {OUT_PATH}", flush=True)
    return 0 if len(merged) >= TARGET else 1


if __name__ == "__main__":
    sys.exit(main())
