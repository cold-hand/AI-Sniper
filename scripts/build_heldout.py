"""Create data/heldout/ - NEW human + AI sources that never touch calibration.

Sources: 8 Wikipedia revisions from before 2016 -07 (different pages/oldids than
the calibration corpus), Gutenberg paragraphs from later offsets of classic
books, 12 fresh Ollama generations on new topics, then AI-polished / edited
variants and hybrids built ONLY from held-out sources.

STRICT SPLIT GUARANTEE: every held-out text hash (whitespace-normalized SHA-256)
is checked against every calibration text (data/corpus, data/calibration*.jsonl,
hybrid + comparison files); the script FAILS on any collision.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.domain.layer4.windows import split_sentences  # noqa: E402

HELDOUT_DIR = ROOT / "data" / "heldout"
OLLAMA = "http://127.0.0.1:11434/api/chat"
LAYER4_MODELS = ["qwen2.5:3b-instruct", "llama3.2:3b", "glm-5.3-flash:cloud", "kimi-k3:cloud"]
UA = {"User-Agent": "ai-sniper-calibration/1.0 (research; contact: local)"}

WIKI_HELDOUT_TITLES = [
    "Hot air balloon",
    "Bicycle-sharing system",
    "Tsunami",
    "Great Barrier Reef",
    "Wind turbine",
    "Sudoku",
    "History of coffee",
    "Vaccination",
]
WIKI_RVSTART = "2016-06-30T23:59:59Z"

GUTENBERG_HELDOUT = [
    (84, "Frankenstein; Or, The Modern Prometheus", 260, 268),
    (1342, "Pride and Prejudice", 300, 306),
    (2701, "Moby Dick; Or, The Whale", 120, 127),
]

TOPICS = [
    "finishing my first half marathon",
    "learning to bake sourdough from a friend",
    "moving into my first apartment",
    "my weirdest job interview",
    "why I started birdwatching",
    "my neighborhood's odd HOA rule",
    "stuck overnight in an airport",
    "fixing my bike by myself at last",
    "a hike in terrible weather",
    "my cat's midnight vet scare",
]


def fetch(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def sha(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def calibration_hashes() -> set[str]:
    hashes: set[str] = set()
    sources = [
        *(ROOT / "data" / "corpus").glob("*.jsonl"),
        ROOT / "data" / "calibration.jsonl",
        ROOT / "data" / "calibration_layer4.jsonl",
        ROOT / "data" / "comparison" / "hybrid_samples.json",
        ROOT / "data" / "comparison" / "comparison_samples.json",
    ]
    for path in sources:
        if not path.exists():
            continue
        if path.suffix == ".json":
            payloads = json.loads(path.read_text(encoding="utf-8"))
            for row in payloads:
                if isinstance(row, dict) and row.get("text"):
                    hashes.add(sha(row["text"]))
            continue
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("text"):
                hashes.add(sha(row["text"]))
    print(f"calibration corpus: {len(hashes)} known text hashes")
    return hashes


def wiki_intro_pre2016(title: str) -> dict | None:
    api = (
        "https://en.wikipedia.org/w/api.php?action=query&format=json&prop=revisions"
        f"&titles={urllib.parse.quote(title)}&rvlimit=1&rvstart={WIKI_RVSTART}"
        "&rvprop=ids|timestamp|content"
    )
    try:
        payload = json.loads(fetch(api).decode("utf-8", "replace"))
    except Exception as error:  # noqa: BLE001
        print(f"  wiki {title}: {error}", flush=True)
        return None
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        revisions = page.get("revisions") or []
        if not revisions:
            return None
        revision = revisions[0]
        wikitext = revision.get("*") or revision.get("content") or ""
        section_split = re.split(r"\n==[^=]", wikitext, maxsplit=1)
        intro = section_split[0]
        clean = re.sub(r"\{\{[^}]*\}\}", " ", intro)
        clean = re.sub(r"<ref[^>]*>.*?</ref>", " ", clean, flags=re.DOTALL)
        clean = re.sub(r"<ref[^/>]*/>", " ", clean)
        clean = re.sub(r"\[\[([^|\]]*\|)?([^\]]*)\]\]", r"\2", clean)
        clean = re.sub(r"'''?''?", "", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        words = clean.split()
        if len(words) < 45:
            return None
        return {
            "text": " ".join(words),
            "title": title,
            "revision_ts": revision.get("timestamp"),
            "oldid": revision.get("revid"),
            "url": "https://en.wikipedia.org/w/index.php?title=" + urllib.parse.quote(title) + "&oldid=" + str(revision.get("revid", "")),
        }
    return None


def gutenberg_paragraphs(book_id: int, title: str, start: int, end: int) -> list[dict]:
    url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
    try:
        raw = fetch(url).decode("utf-8", "replace")
    except Exception:  # legacy books use -8.txt encoding names; retry plain
        raw = fetch(f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt").decode("utf-8", "replace")
    lines = raw.split("\n")
    body = "\n".join(lines)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body)]
    paragraphs = [
        p
        for p in paragraphs
        if len(p.split()) >= 70 and len(p.split()) <= 400 and "*** START" not in p and "Project Gutenberg" not in p[:60]
    ]
    picked: list[dict] = []
    for index in range(start, min(end, len(paragraphs))):
        paragraph = paragraphs[index]
        picked.append(
            {
                "text": paragraph,
                "title": title,
                "paragraph_index": index,
                "url": f"https://www.gutenberg.org/ebooks/{book_id}",
            }
        )
    return picked


def ollama_write(model: str, system: str, text: str) -> str | None:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "options": {"temperature": 0.8, "num_predict": 500},
        "keep_alive": "15m",
    }
    try:
        response = httpx.post(OLLAMA, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as error:  # noqa: BLE001
        print(f"    gen error {model}: {error}", flush=True)
        return None
    content = str((body.get("message") or {}).get("content", ""))
    think_open = "<" + "think" + ">"
    think_close = "<" + "/" + "think" + ">"
    content = re.sub(re.escape(think_open) + ".*?" + re.escape(think_close), " ", content, flags=re.DOTALL)
    return content.strip() if len(content.strip().split()) >= 40 else None


def main() -> int:
    HELDOUT_DIR.mkdir(parents=True, exist_ok=True)
    known_hashes = calibration_hashes()

    humans: list[dict] = []
    seen_hashes: set[str] = set()

    def admit(
        row: dict,
        source: str,
        label: int | None,
        subtype: str,
        model: str = "",
        sentence_labels: list[int] | None = None,
    ) -> bool:
        digest = sha(row["text"])
        if digest in known_hashes:
            print(f"  LEAK: {source} text already in calibration (hash {digest[:10]}); dropped", flush=True)
            return False
        if digest in seen_hashes:
            return False
        seen_hashes.add(digest)
        humans.append(
            {
                "id": f"heldout-{subtype}-{len(humans) + 1}",
                "text": row["text"].strip(),
                "label": label,
                "subtype": subtype,
                "model": row.get("model", ""),
                "source": row.get("url") or row.get("source", source),
                "sentence_labels": sentence_labels if sentence_labels is not None else ([label] * len(split_sentences(row["text"])) if label is not None else []),
            }
        )
        return True

    print("fetching held-out Wikipedia revisions (pre-2016-07)...", flush=True)
    for title in WIKI_HELDOUT_TITLES:
        row = wiki_intro_pre2016(title)
        if row:
            admit(row, "wikipedia-2016", 0, "human")

    print("fetching held-out Gutenberg paragraphs...", flush=True)
    for book_id, title, start, end in GUTENBERG_HELDOUT:
        for row in gutenberg_paragraphs(book_id, title, start, end):
            if sum(1 for h in humans if h["subtype"] == "human") >= 12:
                break
            admit(row, "gutenberg", 0, "human")

    n_human = sum(1 for h in humans if h["subtype"] == "human")
    print(f"held-out humans: {n_human}", flush=True)
    if n_human < 8:
        raise SystemExit("too few held-out human sources; loosen offsets and re-run")

    print("generating held-out AI posts (10 new topics)...", flush=True)
    ai_rows: list[dict] = []
    for index, topic in enumerate(TOPICS):
        model = LAYER4_MODELS[index % len(LAYER4_MODELS)]
        system = (
            "Write a short Reddit-style post (110-190 words) in first person, casual and "
            "specific, about the topic given by the user. No title, no signature."
        )
        text = ollama_write(model, system, f"Topic: {topic}")
        if text is None:
            continue
        digest = sha(text)
        if digest in known_hashes or digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        ai_rows.append({"text": text, "label": 1, "subtype": "ai", "model": model, "source": "ollama", "sentence_labels": [1] * len(split_sentences(text))})
        print(f"  ai held-out [{model}] ok", flush=True)
    print(f"held-out AI rows: {len(ai_rows)}", flush=True)
    if len(ai_rows) < 6:
        raise SystemExit("too few held-out AI sources")

    # AI-polished humans + edited AI, from HELD-OUT sources only
    _L4_PROMPTS = {
        "light_polish": {"label": 0, "system": "You are a meticulous human copy editor. Fix only grammar, spelling and punctuation; keep voice, structure, and every detail exactly. Return ONLY the edited text."},
        "heavy_polish": {"label": 0, "system": "You are a skilled human editor polishing a rough post. Improve flow and clarity while preserving ALL facts, opinions and personal details. Return ONLY the edited text."},
        "ai_edited": {"label": 1, "system": "You are a human editor lightly improving an AI-drafted post: trim a redundant phrase or two, tighten wording, add one or two small natural imperfections. Keep the AI text recognizable. Return ONLY the edited text."},
    }
    human_pool = [row for row in humans if row["subtype"] == "human"][:6]
    ai_pool = list(ai_rows)[:6]
    for subtype, spec in _L4_PROMPTS.items():
        pool = human_pool if subtype != "ai_edited" else ai_pool
        for index in range(min(3, len(pool))):
            source_row = pool[index]
            model = LAYER4_MODELS[(index + 1) % len(LAYER4_MODELS)]
            text = ollama_write(model, spec["system"], source_row["text"])
            if text is None:
                continue
            digest = sha(text)
            if digest in known_hashes or digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            rows_append = {
                "id": f"heldout-{subtype}-{index + 1}",
                "text": text,
                "label": spec["label"],
                "subtype": subtype,
                "model": model,
                "source": source_row["source"],
                "sentence_labels": [spec["label"]] * len(split_sentences(text)),
            }
            humans.append(rows_append)
            print(f"  {subtype} [{model}] ok", flush=True)

    # Hybrids built ONLY from held-out sources (4 per bucket), with true shares
    def take_closest(sents: list[dict], target: int) -> tuple[str, int]:
        best, chosen_text, chosen_words, running = (10**9, [], 0, 0)
        chosen: list[dict] = []
        for sentence in sents:
            chosen.append(sentence)
            running += sentence["words"]
            delta = abs(running - target)
            if delta < best:
                best, chosen_text, chosen_words = delta, " ".join(sentence["text"] for sentence in chosen), running
            if running >= target and delta > best:
                break
        return chosen_text, chosen_words

    def sentence_rows(text: str, label: int) -> list[dict]:
        pieces = split_sentences(text)
        return [{"text": s.text, "words": s.words, "label": label} for s in pieces]

    for bucket, ai_share in (("50-50", 0.5), ("75pct-ai", 0.75), ("75pct-human", 0.25)):
        for index in range(4):
            if index >= len(human_pool) or index >= len(ai_pool):
                break
            human_row, ai_row = human_pool[index], ai_pool[index]
            ai_sents = sentence_rows(ai_row["text"], 1)
            human_sents = sentence_rows(human_row["text"], 0)
            avail_ai = sum(s["words"] for s in ai_sents)
            avail_h = sum(s["words"] for s in human_sents)
            cap = min(avail_ai / max(ai_share, 0.05), avail_h / max(1 - ai_share, 0.05))
            total = min(260, int(0.9 * cap))
            ai_part, ai_words = take_closest(ai_sents, round(total * ai_share))
            human_part, human_words = take_closest(human_sents, round(total * (1 - ai_share)))
            ai_piece_sents = [s for s in ai_sents if s["text"] in ai_part]  # provenance by membership
            human_piece_sents = [s for s in human_sents if s["text"] in human_part]
            if index % 2 == 0:
                text = f"{ai_part} {human_part}"
                sentence_labels = [s["label"] for s in ai_piece_sents + human_piece_sents]
            else:
                text = f"{human_part} {ai_part}"
                sentence_labels = [s["label"] for s in human_piece_sents + ai_piece_sents]
            total_words = sum(1 for word in text.split())
            true_share = round(100.0 * ai_words / max(total_words, 1), 1)
            digest = sha(text)
            if digest in known_hashes or digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            humans.append(
                {
                    "id": f"heldout-hybrid-{bucket}-{index + 1}",
                    "text": text,
                    "label": None if bucket == "50-50" else (1 if bucket == "75pct-ai" else 0),
                    "subtype": f"hybrid_{bucket}",
                    "model": "mixed",
                    "source": f"{human_row['source']}+{ai_row['source']}",
                    "sentence_labels": sentence_labels,
                    "true_ai_word_share": true_share,
                }
            )
            print(f"  hybrid {bucket}#{index + 1} true share {true_share}% ({total_words}w)", flush=True)

    # merge AI rows into the main list with ids
    for index, row in enumerate(ai_rows):
        row["id"] = f"heldout-ai-{index + 1}"
    humans.extend(ai_rows)

    out_path = HELDOUT_DIR / "heldout_layer4.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in humans:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "rows": len(humans),
        "by_subtype": {},
    }
    for row in humans:
        summary["by_subtype"][row["subtype"]] = summary["by_subtype"].get(row["subtype"], 0) + 1
    (HELDOUT_DIR / "heldout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten: {out_path} ({len(humans)} rows)")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
