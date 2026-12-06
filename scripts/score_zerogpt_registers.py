"""Score the v3 register matrix through the ZeroGPT official API.

Rows: data/corpus/ai_registers_v3.jsonl (112 long-register AI) +
data/corpus/human_registers_v3.jsonl (120 long-register humans).
Output: data/calibration_v3/zerogpt_register_scores.jsonl (resume-safe,
flush per row; id == ai reg row line index / human row id).

API path: httpx + input_text + ApiKey header; empty-parse guard active
(a textWords=0/empty-parse is recorded as score:null + misparse:true).
"""
import json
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

OUT = ROOT / "data/calibration_v3/zerogpt_register_scores.jsonl"

rows = []
for line in (ROOT / "data/corpus/ai_registers_v3.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        rows.append({"id": f"zreg-{r['model']}-{r['genre']}-{r['cell_index']}", "label": 1, "genre": r["genre"], "model": r["model"], "text": r["text"]})
for line in (ROOT / "data/corpus/human_registers_v3.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        rows.append({"id": f"z{r['id']}", "label": 0, "genre": r["register"], "model": "human", "text": r["text"]})

done: set[str] = set()
if OUT.exists():
    for line in OUT.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("zerogpt") is not None:
            done.add(rec["id"])
pending = [r for r in rows if r["id"] not in done]
print(f"zerogpt register scoring: {len(rows)} rows total, {len(pending)} pending", flush=True)

settings = Settings.from_env()
if not settings.enable_zerogpt or not settings.zerogpt_api_key:
    print("SKIP: ZERO_GPT_ENABLED / ZERO_GPT_API_KEY not in this shell's env", flush=True)
    sys.exit(3)

inspector = ZeroGptInspector(
    client=ZeroGptClient(
        api_key=settings.zerogpt_api_key,
        base_url=settings.zerogpt_url,
        timeout_s=settings.zerogpt_timeout_s,
    )
)

budget_exceeded = False
written = 0
with OUT.open("a", encoding="utf-8") as handle:
    for n, row in enumerate(pending, 1):
        if budget_exceeded:
            break
        started = time.perf_counter()
        try:
            score = inspector.inspect(row["text"])
            record = {"id": row["id"], "label": row["label"], "genre": row["genre"], "model": row["model"], "words": len(row["text"].split()), "zerogpt": score, "misparse": False, "seconds": round(time.perf_counter() - started, 2)}
        except ZeroGptError as error:
            text = str(error)
            record = {"id": row["id"], "label": row["label"], "genre": row["genre"], "model": row["model"], "words": len(row["text"].split()), "zerogpt": None, "misparse": "EMPTY text" in text, "error": text[:160]}
            if "EMPTY text" not in text and "rate" in text.lower():
                budget_exceeded = True  # stop the whole pass on suspected quota exhaustion
        except Exception as error:  # noqa: BLE001
            record = {"id": row["id"], "label": row["label"], "genre": row["genre"], "model": row["model"], "words": len(row["text"].split()), "zerogpt": None, "misparse": False, "error": str(error)[:160]}
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        written += 1
        if n % 10 == 0:
            print(f"  [{n}/{len(pending)}] last {row['id']} zg={record['zerogpt']}", flush=True)
print(f"written {written} -> {OUT}  (budget_exceeded={budget_exceeded})", flush=True)
