"""Build the BIG external test corpus for the AI-Sniper-only served stack.

Sources (public; MELD-eval is gated so pivoted per product decision 2026-12-06):
  data/external/dactyl_test.parquet (HF ShantanuT01/DACTYL test split)
    - AI rows by `model` (GPT-4o/4o-mini, Claude Sonnet 3.5/Haiku, Gemini 1.5,
      Llama 3.3, DeepSeek-V3, Mistral Large, ...)
    - human rows (model == 'human')
  D:/corpus-webis-tldr-17.zip (Webis-TLDR-17 real Reddit humans, later-offset stream)
Selection:
  - words in [MIN_WORDS, MAX_WORDS] (served contract: judge needs >=200)
  - dedupe by normalized-text sha1 (cross-label dupes dropped too)
  - leakage gate: 20-word shingle overlap against our local calibration/corpus
    files -> row dropped
  - per model x domain cap on AI rows; DACTYL humans capped per domain
Output:
  data/external/bigtest_v1.jsonl ({id,label,generator,domain,text,words,source})
  prints composition.
"""
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/external/dactyl_test.parquet"
WEBIS_ZIP = Path("D:/corpus-webis-tldr-17.zip")
OUT = ROOT / "data/external/bigtest_v1.jsonl"
MIN_WORDS, MAX_WORDS = 200, 2000
AI_CAP = 120  # per model x domain
DACTYL_HUMAN_CAP_PER_DOMAIN = 800
WEBIS_TARGET = 2000
MAX_WEBIS_CANDIDATES = 30_000
WEBIS_OFFSET_LINES = 50_000  # later-offset stream, same discipline as the v3 build
TARGET_TOTAL = 10000

LOCAL_TEXT_FILES = [
    "data/calibration_v3/layer4_v3.jsonl",
    "data/calibration_v3/holdout_v3.jsonl",
    "data/calibration_v2/holdout_v2_1.jsonl",
    "data/corpus/ai_registers_v3.jsonl",
    "data/corpus/human_registers_v3.jsonl",
    "data/calibration.jsonl",
    "data/comparison/hybrid_samples.json",
    "data/heldout/FROZEN.json",
]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def key(t: str) -> str:
    return hashlib.sha1(norm(t).encode()).hexdigest()


def shingles(t: str, n: int = 20) -> set:
    words = re.sub(r"[^a-z0-9' ]", " ", norm(t)).split()
    if len(words) >= n:
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
    return {norm(t)[:200]}


def webis_rows(count: int) -> list[dict]:
    """Webis-TLDR-17 (single .json member, JSONL; fields per sample_human_v3.py)."""
    if not WEBIS_ZIP.exists():
        print(f"webis zip missing at {WEBIS_ZIP} - skipping top-up", flush=True)
        return []
    out: list[dict] = []
    per_sub: Counter = Counter()
    scanned = 0
    with zipfile.ZipFile(WEBIS_ZIP) as z:
        member = next(n for n in z.namelist() if n.endswith(".json"))
        with z.open(member) as raw:
            for raw_line in raw:
                scanned += 1
                if scanned <= WEBIS_OFFSET_LINES:
                    continue
                if len(out) >= MAX_WEBIS_CANDIDATES:
                    break
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                title = str(row.get("normalizedTitle") or row.get("title") or "").strip()
                body = str(row.get("body") or row.get("selftext") or "").strip()
                text = f"{title}\n\n{body}".strip() if body and body != title else title
                w = len(text.split())
                if not (MIN_WORDS <= w <= 600):
                    continue
                sub = str(row.get("subreddit") or "unknown").strip()
                if per_sub.get(sub, 0) >= 5:
                    continue
                if (scanned % 7) != 0:
                    continue
                per_sub[sub] += 1
                if len(out) < WEBIS_TARGET:
                    out.append({"label": 0, "generator": "webis-human", "domain": "reddit", "text": text, "words": w, "source": "webis17"})
        print(f"webis stream: scanned {scanned} lines, {len(out)} rows ({len(per_sub)} subreddits)", flush=True)
    return out


def main() -> int:
    import pyarrow.parquet as pq

    # ---- leakage index over our own data ----
    local_texts, local_sh = set(), set()
    for rel in LOCAL_TEXT_FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        c = 0
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text") or ""
            if not text and row.get("sentence_units"):
                units = row["sentence_units"]
                if isinstance(units, str):
                    import ast

                    units = ast.literal_eval(units)
                text = " ".join(u.strip() for u in units)
            if text:
                local_texts.add(norm(text))
                local_sh.update(shingles(text))
                c += 1
        print(f"leakage index: {rel}: {c}", flush=True)
    print(f"leakage index ready: {len(local_texts)} exact / {len(local_sh)} shingles", flush=True)

    # ---- DACTYL ----
    table = pq.read_table(PARQUET)
    print(f"dactyl columns: {table.column_names}", flush=True)
    data = table.to_pylist()
    print(f"dactyl models: {dict(Counter(str(r.get('model')) for r in data))}", flush=True)
    print(f"dactyl target values: {dict(Counter(str(r.get('target')) for r in data))}", flush=True)

    seen: set[str] = set()
    ai: list[dict] = []
    human_dactyl: list[dict] = []
    dropped_len = 0
    for r in data:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        k = key(text)
        if k in seen:
            continue
        seen.add(k)
        w = len(text.split())
        if not (MIN_WORDS <= w <= MAX_WORDS):
            dropped_len += 1
            continue
        model = str(r.get("model")).strip()
        domain = str(r.get("domain")).strip()
        label = 0 if model.lower().startswith("human") else 1
        row = {"label": label, "generator": "dactyl-human" if label == 0 else model, "domain": domain, "text": text, "words": w, "source": "dactyl-test"}
        (human_dactyl if label == 0 else ai).append(row)
    print(f"dactyl after len/dedupe: ai={len(ai)} human={len(human_dactyl)} (len-dropped {dropped_len})", flush=True)

    capH: Counter = Counter()
    human: list[dict] = []
    for r in human_dactyl:
        capH[r["domain"]] += 1
        if capH[r["domain"]] <= DACTYL_HUMAN_CAP_PER_DOMAIN:
            human.append(r)
    ai_final: list[dict] = []
    capA: Counter = Counter()
    for r in ai:
        k2 = (r["generator"], r["domain"])
        capA[k2] += 1
        if capA[k2] <= AI_CAP:
            ai_final.append(r)
    print(f"after caps: ai={len(ai_final)} dactyl-human={len(human)}", flush=True)

    # ---- leakage gate ----
    def leaked(r: dict) -> bool:
        return key(r["text"]) in local_texts or bool(shingles(r["text"]) & local_sh)

    ai_final = [r for r in ai_final if not leaked(r)]
    human = [r for r in human if not leaked(r)]
    print(f"after leakage gate: ai={len(ai_final)} human={len(human)}", flush=True)

    # ---- webis top-up (product-domain reddit humans) ----
    webis = [r for r in webis_rows(WEBIS_TARGET) if not leaked(r)]
    print(f"webis after leakage gate: {len(webis)}", flush=True)
    human += webis

    # ids
    for r in ai_final:
        r["id"] = f"bt-ai-{key(r['text'])[:10]}"
    for r in human:
        r["id"] = f"bt-hu-{key(r['text'])[:10]}"

    final = ai_final + human
    print(f"FINAL composition: {len(final)} rows (ai={len(ai_final)}, human={len(human)})", flush=True)
    comp = Counter((r["generator"], r["domain"]) for r in final)
    for k3, v in sorted(comp.items()):
        print(f"  {k3}: {v}")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as h:
        for r in final:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"written: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
