"""v4 frozen held-out evaluation (single guarded run).

v4 = v3 document model + the 9th feature: the official ZeroGPT detector,
pre-scored for every corpus row under scripts/score_zerogpt_v4corpus.py
(fit lane: zl4-*; eval lanes here come from the SAME file, source=holdout).

Discipline (per the frozen-eval procedure):
- refuses to start when the checkpoint exists (one-run guarantee)
- re-verifies every FROZEN_V4.json sha256 before scoring
- appends one checkpoint row per scored document (flush); a crash that wrote
  zero rows leaves the one-run guarantee intact
- ZeroGPT features during evaluation come from the PRE-SCORED file through a
  deterministic stub client injected via Container(zerogpt_client_factory=...)
  - the served inspection path is exercised exactly, with zero live API calls
  and zero nondeterminism; the misparse guard runs for real.

Scores BOTH spent holdouts under the candidate as the regression blocks:
  - data/calibration_v3/holdout_v3.jsonl   (v3-holdout: 95 fresh-register rows)
  - data/calibration_v2/holdout_v2_1.jsonl (v2.1 holdout: 287 classic rows)
Writes data/calibration_v3/results_v4/summary_v4.md.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.wilson import wilson_interval  # noqa: E402
from ai_sniper.infrastructure import Container, Settings  # noqa: E402
import dataclasses  # noqa: E402

V3 = ROOT / "data/calibration_v3"
CHECKPOINT = V3 / "eval_checkpoint_v4.jsonl"
OUT_DIR = V3 / "results_v4"
CANDIDATE = ROOT / "config/document_weights_v4_candidate.json"
SCORES = V3 / "zerogpt_v4_scores.jsonl"


def auc(y_true: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos_ranks = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_freeze() -> dict:
    frozen = json.loads((V3 / "FROZEN_V4.json").read_text(encoding="utf-8"))
    failed = []
    for rel, expected in frozen["weights_sha256"].items():
        path = ROOT / rel
        if not path.exists():
            failed.append(f"{rel}: missing")
        elif sha256(path) != expected:
            failed.append(f"{rel}: hash mismatch (expected {expected[:12]}..., got {sha256(path)[:12]}...)")
    if failed:
        print("FROZEN_V4 VERIFICATION FAILED:", flush=True)
        for line in failed:
            print(f"  {line}", flush=True)
        raise SystemExit("frozen-config mismatch - refusing to score (re-freeze first)")
    print(f"freeze verified: {len(frozen['weights_sha256'])} hashes ok", flush=True)
    return frozen


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not row.get("text") and row.get("sentence_units"):
            units = row["sentence_units"]
            if isinstance(units, str):
                import ast

                units = ast.literal_eval(units)
            row["text"] = " ".join(u.strip() for u in units)
        if row.get("text"):
            rows.append(row)
    return rows


def _norm_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


def build_zerogpt_stub():
    """Deterministic stand-in for ZeroGptClient backed by the pre-scored file."""

    latest: dict[str, float] = {}
    for line in SCORES.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("zerogpt") is not None:
            latest[rec["id"]] = float(rec["zerogpt"])

    sources = (
        (V3 / "holdout_v3.jsonl", "zh3"),
        (ROOT / "data/calibration_v2/holdout_v2_1.jsonl", "zv21"),
        (V3 / "layer4_v3.jsonl", "zl4"),
    )
    lookup: dict[str, float] = {}
    for path, prefix in sources:
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            rec_id = f"{prefix}-{row['id']}"
            if rec_id not in latest:
                continue
            text = row.get("text") or ""
            if not text and row.get("sentence_units"):
                units = row["sentence_units"]
                if isinstance(units, str):
                    import ast

                    units = ast.literal_eval(units)
                text = " ".join(u.strip() for u in units)
            lookup[_norm_key(text)] = latest[rec_id]
    print(f"zerogpt stub: {len(lookup)} texts pre-mapped", flush=True)

    class PrecomputedZeroGptClient:
        def __init__(self, settings: Settings) -> None:
            self._words = 0

        def detect(self, text: str) -> dict:
            key = _norm_key(text)
            if key not in lookup:
                raise RuntimeError(f"zerogpt stub: no pre-scored value for text hash {key[:12]}")
            score = lookup[key]
            return {
                "success": True,
                "code": 200,
                "message": "Detection complete",
                "data": {
                    "sentences": [],
                    "isHuman": int(round(100 - score)),
                    "additional_feedback": "",
                    "h": [],
                    "hi": [],
                    "textWords": max(len(text.split()), 1),
                    "aiWords": 0,
                    "fakePercentage": score,
                    "specialIndexes": [],
                    "specialSentences": [],
                    "originalParagraph": "",
                    "feedback": "",
                    "input_text": text[:2000],
                    "id": 0,
                },
            }

    return PrecomputedZeroGptClient


def score_rows(rows: list[dict], container: Container, label: str, checkpoint: Path) -> list[dict]:
    scored = []
    with checkpoint.open("a", encoding="utf-8") as handle:
        for n, row in enumerate(rows, 1):
            started = time.perf_counter()
            try:
                result = container.document_use_case.execute(row["text"])
                like = float(result.ai_likelihood)
                verdict = result.verdict
                share = float(result.estimated_ai_share)
                layer_scores = dict(result.layer_scores) if isinstance(result.layer_scores, dict) else {}
            except Exception as error:  # noqa: BLE001 - record, do not abort the run
                like, verdict, share, layer_scores = None, "error", None, {"error": str(error)[:120]}
                print(f"  [{label} {n}/{len(rows)}] {row['id']} SCORE ERROR {error}", flush=True)
            elapsed = time.perf_counter() - started
            record = {
                "set": label,
                "id": row["id"],
                "label": row.get("label"),
                "category": row.get("category", ""),
                "subtype": row.get("subtype", ""),
                "model": row.get("model", ""),
                "ai_likelihood": like,
                "verdict": verdict,
                "estimated_ai_share": share,
                "layer_scores": layer_scores,
                "words": row.get("words"),
                "seconds": round(elapsed, 2),
            }
            scored.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if like is not None and n % 10 == 0:
                print(f"  [{label} {n}/{len(rows)}] last {row['id']} ai={like:.3f} ({elapsed:.1f}s)", flush=True)
    return scored


def wilson_pct(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    low, high = wilson_interval(k, n)
    return f"{k}/{n} [{low*100:.1f}, {high*100:.1f}]"


def summarize(rows: list[dict], title: str) -> list[str]:
    labels = [int(r["label"]) for r in rows]
    scores = [float(r["ai_likelihood"]) for r in rows if r["ai_likelihood"] is not None]
    if len(scores) != len(rows):
        print(f"  WARNING: {len(rows) - len(scores)} rows failed to score", flush=True)
    good = [r for r in rows if r["ai_likelihood"] is not None]
    y = [int(r["label"]) for r in good]
    s = [float(r["ai_likelihood"]) for r in good]
    auc_v = auc(y, s) if 0 < sum(y) < len(y) else float("nan")
    lines = [f"## {title}", "", f"rows scored: {len(good)} (of {len(rows)}) | ROC-AUC: **{auc_v:.3f}**", ""]
    humans = [r for r in good if r["label"] == 0]
    ais = [r for r in good if r["label"] == 1]
    human_fpr = sum(1 for r in humans if r["ai_likelihood"] > 65)
    tpr = sum(1 for r in ais if r["ai_likelihood"] > 65)
    policy = lambda r: r["ai_likelihood"] > 65 and (r["estimated_ai_share"] or 0) >= 70  # noqa: E731
    pol_fpr = sum(1 for r in humans if policy(r))
    pol_tpr = sum(1 for r in ais if policy(r))
    lines.append(f"- human FPR@65: **{wilson_pct(human_fpr, len(humans))}**")
    lines.append(f"- AI recall@65: **{wilson_pct(tpr, len(ais))}**")
    lines.append(f"- review-policy flag (like>65 AND share>=70): humans **{wilson_pct(pol_fpr, len(humans))}** / AI **{wilson_pct(pol_tpr, len(ais))}**")
    lines.append("- human FPR@65 by subtype:")
    by_sub: dict[str, list] = {}
    for r in humans:
        by_sub.setdefault(r["subtype"] or "human", []).append(r)
    for sub, rr in sorted(by_sub.items()):
        f = sum(1 for r in rr if r["ai_likelihood"] > 65)
        lines.append(f"    {sub:28s} {wilson_pct(f, len(rr))}")
    lines.append("- AI recall@65 by subtype (model):")
    by_reg: dict[str, list] = {}
    for r in ais:
        key = f"{r['subtype']}|{r['model'] or 'base'}"
        by_reg.setdefault(key, []).append(r)
    for key, rr in sorted(by_reg.items()):
        t = sum(1 for r in rr if r["ai_likelihood"] > 65)
        lines.append(f"    {key:56s} {wilson_pct(t, len(rr))}")
    bands = {"unlikely": 0, "uncertain": 0, "likely": 0}
    for r in good:
        if r["verdict"] in bands:
            bands[r["verdict"]] += 1
    lines.append(f"- verdict bands: unlikely {bands['unlikely']} / uncertain {bands['uncertain']} / likely {bands['likely']}")
    lines.append("")
    return lines


def main() -> int:
    if CHECKPOINT.exists():
        raise SystemExit(
            f"{CHECKPOINT} already exists - the v4 eval is a ONE-RUN guarantee; refusing. "
            "If the run crashed before scoring, delete the (empty/absent-rows) checkpoint manually first."
        )
    verify_freeze()

    import os

    if not os.environ.get("ZERO_GPT_ENABLED") or not os.environ.get("ZERO_GPT_API_KEY"):
        raise SystemExit("v4 eval requires ZERO_GPT_ENABLED=true and ZERO_GPT_API_KEY in env (stub client is DI-wired)")

    stub_cls = build_zerogpt_stub()
    settings = dataclasses.replace(Settings.from_env(), document_weights_path=str(CANDIDATE))
    container = Container(settings, zerogpt_client_factory=lambda s: stub_cls(s))
    print("building container (loads models; judge cold-starts on first call)...", flush=True)
    container.build()

    OUT_DIR.mkdir(exist_ok=True)
    all_rows = []
    lane_rows = load_rows(V3 / "holdout_v3.jsonl")
    print(f"v3 holdout rows: {len(lane_rows)}", flush=True)
    all_rows += score_rows(lane_rows, container, "v4-holdout-v3", CHECKPOINT)
    v21_rows = load_rows(ROOT / "data/calibration_v2/holdout_v2_1.jsonl")
    print(f"v2.1 holdout rows: {len(v21_rows)}", flush=True)
    all_rows += score_rows(v21_rows, container, "v4-holdout-v21", CHECKPOINT)

    lines = [f"# v4 frozen evaluation - {len(all_rows)} rows scored", ""]
    lines += summarize([r for r in all_rows if r["set"] == "v4-holdout-v3"], "v3 holdout under v4 candidate (fresh-register comparison)")
    lines += summarize([r for r in all_rows if r["set"] == "v4-holdout-v21"], "v2.1 holdout under v4 candidate (classic regression block)")
    summary = OUT_DIR / "summary_v4.md"
    summary.write_text("".join(lines), encoding="utf-8")
    print(f"written: {summary.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
