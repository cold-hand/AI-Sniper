"""Score the COMPLETE v4 corpus through the ZeroGPT API (three lanes).

Lanes:
  fit       data/calibration_v3/layer4_v3.jsonl         -> zl4-*  (the ONLY rows the v4 refit may read)
  holdout   data/calibration_v2/holdout_v2_1.jsonl     -> zv21-* (eval-only)
  holdout   data/calibration_v3/holdout_v3.jsonl       -> zh3-*  (eval-only)

Output: data/calibration_v3/zerogpt_v4_scores.jsonl (resume-safe by id AND
by normalized-text hash against the completed register pass).
"""
import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.infrastructure.config import Settings  # noqa: E402
from ai_sniper.infrastructure.layer3.zerogpt import (  # noqa: E402
    ZeroGptClient,
    ZeroGptError,
    ZeroGptInspector,
)

OUT = ROOT / "data/calibration_v3/zerogpt_v4_scores.jsonl"
REGISTER_PASS = ROOT / "data/calibration_v3/zerogpt_register_scores.jsonl"


def norm_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


def load_lrows(subdir: str, filename: str, prefix: str, source: str) -> list[dict]:
    """v2_1 note: hyh2 sentence-splice rows carry sentence_units (stringified
    list) instead of full text; join the units the way the corpus builder did."""
    rows = []
    for line in (ROOT / subdir / filename).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "text" in r:
            text = r["text"]
        elif "sentence_units" in r:
            units = r["sentence_units"]
            if isinstance(units, str):
                units = ast.literal_eval(units)
            text = " ".join(u.strip() for u in units)
        else:
            raise KeyError(f"{prefix}-{r['id']}: no text and no sentence_units")
        rows.append({"id": f"{prefix}-{r['id']}", "label": r["label"], "subtype": r.get("subtype") or r.get("category") or r.get("bucket") or "n/a", "text": text, "source": source})
    return rows


rows = [
    *load_lrows("data/calibration_v3", "layer4_v3.jsonl", "zl4", "fit"),
    *load_lrows("data/calibration_v2", "holdout_v2_1.jsonl", "zv21", "holdout"),
    *load_lrows("data/calibration_v3", "holdout_v3.jsonl", "zh3", "holdout"),
]

# carry already-scored register rows (text-hash hit) over, so the fit corpus is complete
known: dict[str, float] = {}
if REGISTER_PASS.exists():
    for line in REGISTER_PASS.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            if rec.get("zerogpt") is not None:
                known[rec["id"]] = rec["zerogpt"]

reg_rows = []
for line in (ROOT / "data/corpus/ai_registers_v3.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        reg_rows.append({"id": f"zreg-{r['model']}-{r['genre']}-{r['cell_index']}", "label": 1, "subtype": r["genre"], "text": r["text"], "source": "fit"})
for line in (ROOT / "data/corpus/human_registers_v3.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        reg_rows.append({"id": f"z{r['id']}", "label": 0, "subtype": r["register"], "text": r["text"], "source": "fit"})

reg_text_to_score = {}
if REGISTER_PASS.exists():
    by_id = {}
    for line in REGISTER_PASS.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            if rec.get("zerogpt") is not None:
                by_id[rec["id"]] = rec
    for r in reg_rows:
        if r["id"] in by_id:
            reg_text_to_score[norm_key(r["text"])] = by_id[r["id"]]["zerogpt"]

done_ids: set[str] = set()
if OUT.exists():
    for line in OUT.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            if rec.get("zerogpt") is not None:
                done_ids.add(rec["id"])

carry = [r for r in rows if r["source"] == "fit" and norm_key(r["text"]) in reg_text_to_score]
carry_map = {norm_key(r["text"]): f"{r['id']}" for r in carry}
todo = []
for r in rows:
    if r["id"] in done_ids:
        continue
    if r["source"] == "fit" and norm_key(r["text"]) in reg_text_to_score:
        continue  # carried from the register pass
    todo.append(r)
print(f"v4 corpus: {len(rows)} rows | carried from register pass: {len(carry)} | to score: {len(todo)}", flush=True)

settings = Settings.from_env()
if not settings.enable_zerogpt or not settings.zerogpt_api_key:
    print("SKIP: ZERO_GPT_ENABLED / ZERO_GPT_API_KEY not in this shell's env", flush=True)
    sys.exit(3)

inspector = ZeroGptInspector(
    client=ZeroGptClient(api_key=settings.zerogpt_api_key, base_url=settings.zerogpt_url, timeout_s=settings.zerogpt_timeout_s)
)

budget_exceeded = False
failure_streak = 0
written = 0
with OUT.open("a", encoding="utf-8") as handle:
    for r in carry:  # write carried rows once
        if r["id"] in done_ids:
            continue
        rec = {"id": r["id"], "label": r["label"], "subtype": r["subtype"], "source": r["source"], "words": len(r["text"].split()), "zerogpt": reg_text_to_score[norm_key(r["text"])], "carried_from": "register_pass"}
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        handle.flush()
        written += 1
    for n, row in enumerate(todo, 1):
        if budget_exceeded:
            break
        started = time.perf_counter()
        words = len(row["text"].split())
        try:
            score = inspector.inspect(row["text"])
            record = {"id": row["id"], "label": row["label"], "subtype": row["subtype"], "source": row["source"], "words": words, "zerogpt": score, "seconds": round(time.perf_counter() - started, 2)}
        except ZeroGptError as error:
            text = str(error)
            record = {"id": row["id"], "label": row["label"], "subtype": row["subtype"], "source": row["source"], "words": words, "zerogpt": None, "error": text[:200]}
            if ("credit" in text.lower() or "quota" in text.lower() or "rate" in text.lower()
                    or "not enough" in text.lower()):
                budget_exceeded = True  # billing/throttle state - stop the WHOLE pass
            else:
                failure_streak += 1
                if failure_streak >= 20:
                    budget_exceeded = True  # unknown degradation - stop instead of hammering
            if budget_exceeded:
                break
        except Exception as error:  # noqa: BLE001
            record = {"id": row["id"], "label": row["label"], "subtype": row["subtype"], "source": row["source"], "words": words, "zerogpt": None, "error": str(error)[:200]}
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        written += 1
        if n % 25 == 0:
            print(f"  [{n}/{len(todo)}] last {row['id']} zg={record.get('zerogpt')}", flush=True)
print(f"written {written} -> {OUT}  (budget_exceeded={budget_exceeded})", flush=True)
