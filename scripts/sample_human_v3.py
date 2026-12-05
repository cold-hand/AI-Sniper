"""FRESH long-register human anchors for v3 (both failing registers).

register=reddit_long: Webis-TLDR-17 (Zenodo 1043504, CC BY 4.0, md5 pinned),
forced 300-460-word bucket, per-subreddit cap tightened to 6, every v2-selected
text skipped by hash/shingle up front so selection lands at LATER positions
than v2's top-of-stream picks.
register=fiction_long: Gutenberg public-domain fiction, 3+ paragraph merges to
300-460 words, only book ids never referenced by v1/v2/heldout provenance.

Leakage: after selection, the exact-hash + 12-word shingle gate runs against
EVERY sealed file under data/ (.jsonl/.json) - a hard error on any hit, and
the same gate is consulted per-candidate during selection (skip, not abort).

Output: data/corpus/human_registers_v3.jsonl (train-only; the v3 holdout is
built later from other offsets, post-freeze, per the v2 discipline).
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
    ForbiddenIndex,
    assert_no_leakage,
    build_forbidden_index,
    shingle_hashes,
    text_hash,
)

OUT = ROOT / "data" / "corpus" / "human_registers_v3.jsonl"
WEBIS_ZIP = Path("D:/corpus-webis-tldr-17.zip")
WEBIS_MD5 = "e2fb1d5026cdb895ea640bdb134d0398"

SEED = 20261204
WEBIS_TARGET = 60
GUTEN_TARGET = 60
WORDS_MIN, WORDS_MAX = 300, 460
MAX_PER_SUBREDDIT = 6
FETCH_PAUSE_S = 1.5

FIC_URL = "https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
# public-domain literary fiction, ordered (longest/most reliable first)
GUTEN_CANDIDATES = [
    2701, 1184, 2600, 2542, 1400, 1260, 768, 84, 46, 345,
    174, 11, 76, 120, 158, 996, 105, 1250, 521, 2554,
    1952, 514, 2814, 2500, 219,
]

PG_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
PG_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)


def used_gutenberg_ids() -> set[int]:
    ids: set[int] = set()
    pattern = re.compile(r"gutenberg\.org/(?:cache/epub/|files/|dirs/)(\d+)")
    for path in ROOT.joinpath("data").rglob("*"):
        if path.suffix not in (".jsonl", ".json"):
            continue
        try:
            raw = path.read_text(encoding="utf-8-sig", errors="ignore")
        except OSError:
            continue
        for match in pattern.finditer(raw):
            ids.add(int(match.group(1)))
    return ids


def sealed_files() -> list[Path]:
    return sorted(p for p in ROOT.joinpath("data").rglob("*") if p.suffix in (".jsonl", ".json"))


def collides(text: str, index: ForbiddenIndex) -> bool:
    if text_hash(text) in index.text_hashes:
        return True
    return bool(shingle_hashes(text) & index.shingle_hashes)


def sample_webis(index: ForbiddenIndex) -> list[dict]:
    import zipfile

    digest = hashlib.md5()
    with WEBIS_ZIP.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    assert digest.hexdigest() == WEBIS_MD5, "Webis zip md5 mismatch"
    print("webis md5 ok", flush=True)

    picked: list[dict] = []
    per_sub: dict[str, int] = {}
    rng = random.Random(SEED)
    scanned = 0
    with zipfile.ZipFile(WEBIS_ZIP) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".json"))
        with archive.open(member) as raw:
            for raw_line in raw:
                scanned += 1
                if len(picked) >= WEBIS_TARGET:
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
                picked.append({
                    "text": anonymized,
                    "register": "reddit_long",
                    "subreddit": subreddit,
                    "words": words,
                    "_order": rng.random(),
                })
                per_sub[subreddit] = per_sub.get(subreddit, 0) + 1
    print(f"webis: scanned {scanned} lines, picked {len(picked)} long rows "
          f"(subreddits={len(per_sub)})", flush=True)
    return picked


def gutenberg_paragraph_merges(book_text: str) -> list[tuple[int, str]]:
    text = PG_START.sub(" ", book_text)
    text = PG_END.sub(" ", text)
    text = re.sub(r"\r\n", "\n", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    good = [
        p
        for p in paragraphs
        if not p.startswith(("http", "[Illustration", "_[")) and "Project Gutenberg" not in p[:80]
    ]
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


def sample_gutenberg(index: ForbiddenIndex, used_ids: set[int]) -> list[dict]:
    import httpx

    picked: list[dict] = []
    PER_BOOK_CAP = 10
    tried = 0
    for bid in GUTEN_CANDIDATES:
        if len(picked) >= GUTEN_TARGET:
            break
        if bid in used_ids:
            continue
        tried += 1
        url = FIC_URL.format(bid=bid)
        try:
            time.sleep(FETCH_PAUSE_S)
            response = httpx.get(url, timeout=60.0, follow_redirects=True)
            response.raise_for_status()
            book_text = response.text
        except Exception as error:  # noqa: BLE001 - dead sources skip, not kill
            print(f"  gutenberg {bid}: skip ({error})", flush=True)
            continue
        title_match = re.search(r"^Title:\s*(.+)$", book_text[:2000], re.MULTILINE)
        title = title_match.group(1).strip() if title_match else f"gutenberg-{bid}"
        passages = gutenberg_paragraph_merges(book_text)
        added = 0
        for words, text in passages:
            if len(picked) >= GUTEN_TARGET or added >= PER_BOOK_CAP:
                break
            if collides(text, index):
                continue
            picked.append({
                "text": text,
                "register": "fiction_long",
                "book_id": bid,
                "title": title,
                "words": words,
            })
            added += 1
        print(f"  gutenberg {bid} ({title}): +{added} passages", flush=True)
    print(f"gutenberg: tried {tried} new books, picked {len(picked)}", flush=True)
    return picked


def main() -> int:
    index = build_forbidden_index(sealed_files())
    print(f"forbidden index built from {len(sealed_files())} sealed files "
          f"({len(index.text_hashes)} texts, {len(index.shingle_hashes)} shingles)", flush=True)

    used_ids = used_gutenberg_ids()
    print(f"gutenberg ids already referenced in sealed data: {sorted(used_ids)}", flush=True)

    rows = sample_webis(index) + sample_gutenberg(index, used_ids)
    rng = random.Random(SEED)
    webis = [r for r in rows if r["register"] == "reddit_long"]
    guten = [r for r in rows if r["register"] == "fiction_long"]
    rng.shuffle(webis)
    rng.shuffle(guten)

    samples = []
    for n, row in enumerate(webis + guten, 1):
        samples.append({"id": f"hv3-{n:04d}", "text": row["text"]})
    assert_no_leakage(samples, index)  # hard double-check after selection

    OUT.parent.mkdir(parents=True, exist_ok=True)
    index_n = 0
    with OUT.open("w", encoding="utf-8") as handle:
        for group in (webis, guten):
            for row in group:
                index_n += 1
                handle.write(
                    json.dumps(
                        {
                            "id": f"hv3-{index_n:04d}",
                            "label": 0,
                            "category": "human",
                            "register": row["register"],
                            "source": "webis-tldr17" if row["register"] == "reddit_long" else "gutenberg",
                            "subreddit": row.get("subreddit"),
                            "book_id": row.get("book_id"),
                            "title": row.get("title"),
                            "words": row["words"],
                            "split": "train",
                            "text": row["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    webis_n = len(webis)
    print(f"wrote {index_n} rows -> {OUT} (reddit_long {webis_n} / fiction_long {index_n - webis_n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
