"""Build the MELD-eval external test corpus for the AI-Sniper-only stack.

Sources:
  data/external/meld_eval.jsonl (HF anon-review-meld-2026/meld-eval)
    - AI:   label 1, attack == 'none', generators {gpt-5.4-mini, gemini-3-flash, claude-haiku}
    - human: label 0 (paired human seeds)
Selection:
  - >= MIN_WORDS words (our served contract: judge refuses <200; short rows
    under-sample window features and read as a length artifact)
  - dedupe by normalized-text sha1
  - leakage gate: 20-word shingle overlap against every text in our local
    calibration/corpus/holdout files -> row dropped
  - per generator x domain cap on AI rows; humans uncapped (then balanced to target)
Output:
  data/external/meld_test_v1.jsonl  ({id,label,generator,domain,text,words,source})
  prints composition + leakage/hit counts.
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external/meld_eval.jsonl"
OUT = ROOT / "data/external/meld_test_v1.jsonl"
MAX_WORDS = 2000
MIN_WORDS = 200
AI_CAP_PER_GEN_DOMAIN = 150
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


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def shingles(t: str, n: int = 20) -> set[str]:
    words = re.sub(r"[^a-z0-9' ]", " ", norm_text(t)).split()
    return {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 0))} if len(words) >= n else {norm_text(t)[:200]}


def main() -> int:
    if not SRC.exists():
        print(f"missing {SRC}")
        return 1

    # ---- leakage index over our own data ----
    local_texts: set[str] = set()
    local_shingles: set[str] = set()
    for rel in LOCAL_TEXT_FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        count = 0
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
            if not text:
                continue
            local_texts.add(norm_text(text))
            local_shingles.update(shingles(text))
            count += 1
        print(f"leakage index: {rel}: {count} texts (index {len(local_shingles)} shingles)", flush=True)
    print(f"leakage index ready: {len(local_texts)} exact, {len(local_shingles)} shingles", flush=True)

    # ---- read MELD ----
    ai_rows: list[dict] = []
    human_rows: list[dict] = []
    seen: set[str] = set()
    stats = Counter()
    if SRC.suffix == "" or SRC.stat().st_size < 50_000_000:
        lines = SRC.read_text(encoding="utf-8-sig").splitlines()
    else:  # stream big file
        lines = SRC.open(encoding="utf-8-sig")
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            stats["bad_json"] += 1
            continue
        label = row.get("label")
        generator = row.get("generator", "")
        text = row.get("text") or ""
        if not text:
            stats["empty"] += 1
            continue
        key = hashlib.sha1(norm_text(text).encode()).hexdigest()
        if key in seen:
            stats["dupe"] += 1
            continue
        seen.add(key)
        words = len(text.split())
        if words < MIN_WORDS or words > MAX_WORDS:
            stats[f"len_out_{generator if label == 1 else 'human'}"] += 1
            continue
        if label == 0:
            human_rows.append({"id": f"mh-{row.get('id', key[:8])}", "label": 0, "generator": "human", "domain": row.get("domain", "n/a"), "text": text, "words": words, "prompt_id": row.get("prompt_id", ""), "meld_source_id": row.get("id", "")})
        elif label == 1 and row.get("attack") in (None, "none") and generator in ("gpt-5.4-mini", "gemini-3-flash", "claude-haiku"):
            ai_rows.append({"id": f"mx-{row.get('id', key[:8])}", "label": 1, "generator": generator, "domain": row.get("domain", "n/a"), "text": text, "words": words, "prompt_id": row.get("prompt_id", ""), "meld_source_id": row.get("id", "")})
        else:
            stats[f"skipped_{generator}_{row.get('attack')}"] += 1
    print(f"meld parsed: ai_clean={len(ai_rows)} human={len(human_rows)} stats={dict(stats)}", flush=True)

    # ---- leakage gate ----
    kept_ai, dropped = [], 0
    cap = Counter()
    for r in ai_rows:
        key = hashlib.sha1(norm_text(r["text"]).encode()).hexdigest()
        if key in local_texts or shingles(r["text"]) & local_shingles:
            dropped += 1
            continue
        k = (r["generator"], r["domain"])
        cap[k] += 1
        if cap[k] > AI_CAP_PER_GEN_DOMAIN:
            dropped += 1
            continue
        kept_ai.append(r)
    kept_hu = []
    for r in human_rows:
        key = hashlib.sha1(norm_text(r["text"]).encode()).hexdigest()
        if key in local_texts or shingles(r["text"]) & local_shingles:
            dropped += 1
            continue
        kept_hu.append(r)
    print(f"leakage gate: dropped {dropped}; kept ai={len(kept_ai)} human={len(kept_hu)}", flush=True)

    # ---- balance to target ----
    n_ai = len(kept_ai)
    n_hu = min(len(kept_hu), max(TARGET_TOTAL - n_ai, n_ai))  # at least match AI count
    if len(kept_hu) > n_hu:
        kept_hu = kept_hu[:n_hu]
    final = kept_hu + kept_ai
    print(f"final composition: {len(final)} rows (ai={len(kept_ai)}, human={len(kept_hu)})", flush=True)
    comp = Counter((r["generator"], r["domain"]) for r in final)
    for k, v in sorted(comp.items()):
        print(f"  {k}: {v}")
    with OUT.open("w", encoding="utf-8") as h:
        for r in final:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"written: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
