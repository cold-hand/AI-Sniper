"""Score the frozen BIG external test corpus with the SERVED AI-Sniper stack.

Guards:
- refuses to run unless config/document_weights.json sha256 == FROZEN_MELD_TEST['served_document_weights_sha256']
  (the test measures exactly the deployed artifact)
- checkpoint-resumable (this is a pure evaluation corpus, no refit follows; restarts
  skip ids already scored); scoring appends one row per document, flush per row.
- the container is built WITHOUT ZERO_GPT (served contract, AI-Sniper only)

Output: data/external/results_meld/summary_meld.md
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dataclasses  # noqa: E402

from ai_sniper.infrastructure import Container, Settings  # noqa: E402
from ai_sniper.evaluation.wilson import wilson_interval  # noqa: E402

SERVICE = ROOT / "config/document_weights.json"
FROZEN = ROOT / "data/external/FROZEN_BIGTEST.json"
CORPUS = ROOT / "data/external/bigtest_v1.jsonl"
CHECKPOINT = ROOT / "data/external/bigtest_checkpoint.jsonl"
OUT_DIR = ROOT / "data/external/results_bigtest"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    actual = sha256(SERVICE)
    if actual != frozen["served_document_weights_sha256"]:
        raise SystemExit(
            f"served weights changed since the freeze ({actual[:12]} != {frozen['served_document_weights_sha256'][:12]}) - re-freeze first"
        )
    print(f"freeze verified: served weights sha {actual[:12]} == frozen", flush=True)


def score() -> list[dict]:
    if "ZERO_GPT_ENABLED" in {k.upper() for k in __import__("os").environ}:
        print("note: ZERO_GPT_ENABLED present in env but the layer is excluded by design; serving without it")
    settings = Settings.from_env()
    container = Container(settings)
    print("building container (loads models; judge cold-starts on first call)...", flush=True)
    container.build()

    done: set[str] = set()
    if CHECKPOINT.exists():
        for line in CHECKPOINT.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("ai_likelihood") is not None:
                    done.add(r["id"])
    rows = [json.loads(l) for l in CORPUS.open(encoding="utf-8") if l.strip()]
    pending = [r for r in rows if r["id"] not in done]
    print(f"corpus: {len(rows)} rows | already scored: {len(done)} | pending: {len(pending)}", flush=True)

    scored = []
    with CHECKPOINT.open("a", encoding="utf-8") as handle:
        for n, row in enumerate(pending, 1):
            started = time.perf_counter()
            try:
                result = container.document_use_case.execute(row["text"])
                record = {
                    "id": row["id"],
                    "label": row["label"],
                    "generator": row["generator"],
                    "domain": row["domain"],
                    "words": row["words"],
                    "ai_likelihood": float(result.ai_likelihood),
                    "verdict": result.verdict,
                    "estimated_ai_share": float(result.estimated_ai_share),
                    "layer_scores": dict(result.layer_scores) if isinstance(result.layer_scores, dict) else {},
                    "seconds": round(time.perf_counter() - started, 2),
                }
            except Exception as error:  # noqa: BLE001
                record = {"id": row["id"], "label": row["label"], "generator": row["generator"], "domain": row["domain"], "words": row["words"], "ai_likelihood": None, "verdict": "error", "error": str(error)[:160]}
                print(f"  [{n}/{len(pending)}] {row['id']} SCORE ERROR {error}", flush=True)
            scored.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if record["ai_likelihood"] is not None and n % 25 == 0:
                print(f"  [{n}/{len(pending)}] last {row['id']} ai={record['ai_likelihood']:.1f} ({record['seconds']}s)", flush=True)
    return scored


def summarize(all_scored: list[dict]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    good = [r for r in all_scored if r.get("ai_likelihood") is not None]
    ai = [r for r in good if r["label"] == 1]
    hu = [r for r in good if r["label"] == 0]

    def wil(k: int, n: int) -> str:
        if n == 0:
            return "n/a"
        lo, hi = wilson_interval(k, n)
        return f"{k}/{n} [{lo*100:.1f}, {hi*100:.1f}]"

    lines = [f"# BIG external test (DACTYL+Webis) - {len(good)} rows scored (served stack, no ZeroGPT)", ""]
    auc_cache: dict[tuple, float] = {}

    def auc(y: list[int], s: list[float]) -> float:
        key = id(y)
        data = sorted(zip(s, y))
        n1, n0 = sum(y), len(y) - sum(y)
        if not n1 or not n0:
            return float("nan")
        rank_of, idx = {}, 0
        while idx < len(data):
            j = idx
            while j < len(data) and data[j][0] == data[idx][0]:
                j += 1
            rank = (idx + j - 1) / 2 + 1
            for val, _ in data[idx:j]:
                rank_of[val] = rank
            idx = j
        return (sum(rank_of[s] for s, l in zip(s, y) if l == 1) - n1 * (n1 + 1) / 2) / (n0 * n1)

    for bar in (20, 65):
        tpr = sum(1 for r in ai if r["ai_likelihood"] > bar)
        fpr = sum(1 for r in hu if r["ai_likelihood"] > bar)
        lines.append(f"- **@{bar}**: AI recall {wil(tpr, len(ai))} | human flagged {wil(fpr, len(hu))}")

    ys = [int(r["label"]) for r in good]
    ss = [float(r["ai_likelihood"]) for r in good]
    lines.append(f"- ROC-AUC overall: **{auc(ys, ss):.4f}**")
    lines.append("")

    lines.append("## AI recall by generator x domain (verdict @65 / flag @20)")
    bygd = defaultdict(list)
    for r in ai:
        bygd[(r["generator"], r["domain"])].append(r)
    for (g, d), rr in sorted(bygd.items()):
        t65 = sum(1 for r in rr if r["ai_likelihood"] > 65)
        t20 = sum(1 for r in rr if r["ai_likelihood"] > 20)
        med = sorted(r["ai_likelihood"] for r in rr)[len(rr) // 2]
        lines.append(f"    {g:18s} {d:10s} n={len(rr):4d}  @65 {wil(t65, len(rr))}  @20 {wil(t20, len(rr))}  median {med:.1f}")

    lines.append("")
    lines.append("## Human flag rate by domain (verdict @65 / flag @20)")
    byd = defaultdict(list)
    for r in hu:
        byd[r["domain"]].append(r)
    for d, rr in sorted(byd.items()):
        f65 = sum(1 for r in rr if r["ai_likelihood"] > 65)
        f20 = sum(1 for r in rr if r["ai_likelihood"] > 20)
        lines.append(f"    {d:10s} n={len(rr):4d}  @65 {wil(f65, len(rr))}  @20 {wil(f20, len(rr))}")

    bands = Counter()
    for r in good:
        bands[r["verdict"]] += 1
    lines.append("")
    lines.append(f"- verdict bands: {dict(bands)}")
    errs = len(all_scored) - len(good)
    if errs:
        lines.append(f"- SCORE ERRORS: {errs}")
    lines.append("")

    out = OUT_DIR / "summary_bigtest.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {out}", flush=True)
    print("\n".join(lines), flush=True)


def main() -> int:
    verify()
    if not CORPUS.exists():
        raise SystemExit(f"{CORPUS} missing - run scripts/build_meld_test.py first")
    all_scored = []
    if CHECKPOINT.exists():
        for line in CHECKPOINT.open(encoding="utf-8"):
            if line.strip():
                all_scored.append(json.loads(line))
    all_scored += score()
    summarize(all_scored)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
