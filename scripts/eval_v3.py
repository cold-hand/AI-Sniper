"""v3 frozen held-out evaluation (single guarded run).

Discipline enforced INSIDE this script (per the frozen-eval procedure):
- refuses to start when the checkpoint file exists (one-run guarantee)
- re-verifies every FROZEN_V3.json sha256 before scoring
- appends one checkpoint row per scored document (flush); a crash that wrote
  zero rows leaves the one-run guarantee intact

Scores data/calibration_v3/holdout_v3.jsonl under the CANDIDATE document
weights, then (comparison only, never training data) rescores the SPENT
v2.1 holdout under v3 for a like-for-like regression block.
Writes data/calibration_v3/results_v3/summary_v3.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.wilson import wilson_interval  # noqa: E402
from ai_sniper.infrastructure import Container, Settings  # noqa: E402
import dataclasses  # noqa: E402

V3 = ROOT / "data/calibration_v3"
CHECKPOINT = V3 / "eval_checkpoint_v3.jsonl"
OUT_DIR = V3 / "results_v3"


def auc(y_true: list[int], scores: list[float]) -> float:
    """Mann-Whitney AUC, rank-based and tie-safe (house formula)."""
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
    frozen = json.loads((V3 / "FROZEN_V3.json").read_text(encoding="utf-8"))
    failed = []
    for rel, expected in frozen["weights_sha256"].items():
        path = ROOT / rel
        if not path.exists():
            failed.append(f"{rel}: missing")
        elif sha256(path) != expected:
            failed.append(f"{rel}: hash mismatch (expected {expected[:12]}..., got {sha256(path)[:12]}...)")
    if failed:
        print("FROZEN_V3 VERIFICATION FAILED:", flush=True)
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
            row["text"] = ("\n\n" if any("\n" in u for u in units) else " ").join(units)
        if row.get("text"):
            rows.append(row)
    return rows


def score_rows(rows: list[dict], container: Container, label: str, checkpoint: Path) -> list[dict]:
    """Score and append one checkpoint row per document; resume is forbidden (one-run)."""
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
    flagged = lambda rr: [r for r in good if r["ai_likelihood"] > 65]  # noqa: E731
    humans = [r for r in good if r["label"] == 0]
    ais = [r for r in good if r["label"] == 1]
    human_fpr = sum(1 for r in humans if r["ai_likelihood"] > 65)
    tpr = sum(1 for r in ais if r["ai_likelihood"] > 65)
    lines.append(f"- human FPR@65: **{wilson_pct(human_fpr, len(humans))}** (TNR {wilson_pct(len(humans)-human_fpr, len(humans))})")
    lines.append(f"- AI recall@65: **{wilson_pct(tpr, len(ais))}**")
    lines.append("- human FPR by subtype:")
    by_sub: dict[str, list] = {}
    for r in humans:
        by_sub.setdefault(r["subtype"] or "human", []).append(r)
    for sub, rr in sorted(by_sub.items()):
        f = sum(1 for r in rr if r["ai_likelihood"] > 65)
        lines.append(f"    {sub:28s} {wilson_pct(f, len(rr))}")
    lines.append("- AI recall by subtype (model):")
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
            f"{CHECKPOINT} already exists - the v3 eval is a ONE-RUN guarantee; refusing. "
            "If the run crashed before scoring, delete the (empty/absent-rows) checkpoint manually first."
        )
    frozen = verify_freeze()
    candidate = ROOT / "config/document_weights_v3_candidate.json"

    rows = load_rows(V3 / "holdout_v3.jsonl")
    print(f"v3 holdout rows: {len(rows)}", flush=True)
    if not rows:
        raise SystemExit("holdout_v3.jsonl missing/empty - run scripts/build_heldout_v3.py first (post-freeze)")

    settings = dataclasses.replace(Settings.from_env(), document_weights_path=str(candidate))
    container = Container(settings)
    print("building container (loads models; judge cold-starts on first call)...", flush=True)
    container.build()

    scored = score_rows(rows, container, "v3-holdout", CHECKPOINT)

    # regression comparison: score the SPENT v2.1 holdout under v3 (never training)
    v21 = load_rows(ROOT / "data/calibration_v2/holdout_v2_1.jsonl")
    print(f"v2.1 holdout rows (comparison block): {len(v21)}", flush=True)
    scored_v21 = score_rows(v21, container, "v21-regression", CHECKPOINT)

    lines = [
        "# v3 frozen held-out evaluation (candidate document model)",
        "",
        f"freeze: FROZEN_V3.json (commit {frozen.get('git_commit')}), verified {len(frozen['weights_sha256'])} hashes",
        f"scoring mode: in-process document_use_case, DOCUMENT_WEIGHTS_PATH=candidate, window 180/90, 4-bit",
        "",
    ]
    lines += summarize(scored, "v3 holdout (fresh long-register humans + fresh register AI)")
    lines += ["  **qwen rows caveat**: qwen2.5:3b-instruct is the scoring backbone family - read its line separately, never averaged", ""]
    lines += summarize(scored_v21, "v2.1 holdout rescored under v3 (regression comparison; the rows are spent for reporting, never training)")
    lines += [
        "- v2.1 reference numbers (under the v2-era served model): AUC 0.817, human FPR 1.0% [1.0,32.6-ish], AI recall 32.2%",
        "",
        "single-run checkpoint: data/calibration_v3/eval_checkpoint_v3.jsonl (append-only, one row per scored document)",
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary_v3.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten: {OUT_DIR / 'summary_v3.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
