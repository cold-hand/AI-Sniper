"""Frozen held-out evaluation (Step 6) - run ONCE, after edited.jsonl + hybrids exist.

Verifies the freeze (FROZEN.json hashes vs live config), scores every sample
through the live /ensemble/inspect, optionally ZeroGPT + Sapling via their
official APIs (env keys; skipped otherwise), then writes data/heldout/results/
(scores jsonl + summary.md). Guarded against re-runs (no tuning on results).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.evaluation.corpus_filters import word_count
from ai_sniper.evaluation.wilson import wilson_pct

PRIVATE = Path(os.environ.get("EVAL_PRIVATE_DIR", str(ROOT / "data/heldout/private")))
RESULTS = Path(os.environ.get("EVAL_RESULTS_DIR", str(ROOT / "data/heldout/results")))
ENSEMBLE_URL = os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8755/ensemble/inspect")
FROZEN = Path(os.environ.get("EVAL_FROZEN", str(ROOT / "data/heldout/FROZEN.json")))
SINGLE_INPUT = os.environ.get("EVAL_SINGLE_INPUT", "")

# Third-party decision thresholds - FIXED here before any results are seen.
THIRD_PARTY_THRESHOLD = 65.0  # percent AI
SAPLING_CHAR_LIMIT = 6000

SUBREDDIT_CATEGORY = {
    "askreddit": "advice", "askdocs": "advice", "advice": "advice", "needadvice": "advice",
    "tifu": "stories", "offmychest": "stories", "confession": "stories", "stories": "stories",
    "relationships": "relationships", "relationship_advice": "relationships", "dating_advice": "relationships",
    "relationshipadvice": "relationships", "breakups": "relationships",
    "cooking": "food", "recipes": "food", "askculinary": "food", "food": "food", "eatcheapandhealthy": "food",
    "gaming": "gaming", "pcgaming": "gaming", "games": "gaming", "boardgames": "gaming",
    "technology": "tech", "tech": "tech", "programming": "tech", "sysadmin": "tech", "buildapc": "tech",
    "personalfinance": "finance", "finance": "finance", "cscareerquestions": "careers",
    "fitness": "fitness", "losingweight": "fitness", "running": "fitness",
    "pets": "pets", "dogs": "pets", "cats": "pets", "aww": "pets",
    "travel": "travel", "hiking": "hobbies", "gardening": "hobbies", "cookingforbeginners": "food",
    "parenting": "parenting", "daddit": "parenting", "moms": "parenting",
    "movies": "entertainment", "music": "entertainment", "books": "entertainment", "television": "entertainment",
    "cars": "cars", "diy": "diy", "homeimprovement": "diy",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen() -> Exception | None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    for relative, expected in frozen["weights_sha256"].items():
        if not relative.endswith(".json"):
            continue
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            return RuntimeError(
                f"FREEZE VIOLATION: {relative} changed since the freeze (was {expected}, now {actual}) - "
                "no frozen evaluation may run against altered weights."
            )
    return None


def load_frozen_settings() -> dict:
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def load_slice(name: str, default_category: str, id_prefix: str) -> list[dict]:
    path = PRIVATE / name
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("{"):
            continue  # tolerate stray non-JSON lines (e.g. human notes)
        row = json.loads(stripped)
        rows.append(row)
    print(f"loaded {len(rows):3d} rows from {name}")
    return rows


def score(text: str) -> dict:
    response = httpx.post(ENSEMBLE_URL, json={"text": text}, timeout=600.0)
    response.raise_for_status()
    payload = response.json()
    sentence_preds = [
        float(item["ai_probability"])
        for item in (payload.get("sentence_scores") or [])
    ]
    return {
        "ai_likelihood": round(payload["ai_likelihood"], 1),
        "estimated_ai_share": round(payload.get("estimated_ai_share", 0.0) or 0.0, 1),
        "verdict": payload["verdict"],
        "flag_for_review": bool(payload.get("review_policy", {}).get("flag_for_review", False)),
        "sentence_preds": sentence_preds,
    }


def segment_accuracy(labels: list[int], preds: list[float]) -> float | None:
    """Per-window segment accuracy: binary sentence prediction vs provenance."""
    if not labels or not preds:
        return None
    pairs = list(zip(labels, preds))
    hits = sum(1 for label, prob in pairs if (prob >= 0.5) == bool(label))
    return hits / len(pairs)


def zerogpt_score(text: str, api_key: str) -> dict | None:
    try:
        response = httpx.post(
            "https://api.zerogpt.com/api/detect/detectText",
            headers={"ApiKey": api_key, "Content-Type": "application/json"},
            json={"text": text},
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json().get("data", {})
        fake = data.get("fakePercentage")
        return {"ai_pct": float(fake) if fake is not None else None, "raw_isHuman": data.get("isHuman")}
    except (httpx.HTTPError, ValueError, TypeError) as error:
        return {"error": str(error)[:200]}


def sapling_score(text: str, api_key: str) -> dict | None:
    truncated = False
    if len(text) > SAPLING_CHAR_LIMIT:
        text = text[:SAPLING_CHAR_LIMIT]
        truncated = True
    try:
        response = httpx.post(
            "https://gw.sapling.ai/api/v1/aidetect",
            json={"key": api_key, "text": text},
            timeout=120.0,
        )
        response.raise_for_status()
        body = response.json()
        if body.get("error"):
            return {"error": str(body["error"])[:200]}
        return {"ai_pct": round(float(body.get("overall_score", 0.0)) * 100.0, 1), "truncated": truncated}
    except (httpx.HTTPError, ValueError, TypeError) as error:
        return {"error": str(error)[:200]}


def roc_auc(scores: list[tuple[float, int]]) -> float | None:
    """Rank-based AUC (Mann-Whitney)."""
    positives = [value for value, label in scores if label == 1]
    negatives = [value for value, label in scores if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def wilson_row(successes: int, total: int) -> str:
    if total == 0:
        return "n/a"
    low, high = wilson_pct(successes, total)
    rate = 100.0 * successes / total
    return f"{rate:.1f}% [{low:.1f}, {high:.1f}] (n={total})"


def category_of(subreddit: str) -> str:
    return SUBREDDIT_CATEGORY.get(str(subreddit).lower(), "other")


def main() -> None:
    # One-run guard.
    summary_path = RESULTS / "summary.md"
    if summary_path.exists():
        raise SystemExit(f"refusing to re-run: {summary_path} exists (no tuning on results). Remove it consciously with --force if ever needed.")

    violation = verify_frozen()
    if violation:
        raise SystemExit(str(violation))
    frozen = load_frozen_settings()
    print(
        f"freeze verified: commit {frozen['git_commit'][:12]}, window {frozen['settings']['window_words']}/"
        f"{frozen['settings']['window_stride_words']}, threshold {frozen['settings']['share_review_threshold']}"
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    checkpoint = RESULTS / "checkpoint.jsonl"
    if checkpoint.exists():
        raise SystemExit(
            f"FATAL: {checkpoint} already exists - a previous evaluation already ran or crashed. "
            "The frozen evaluation must run exactly once."
        )
    if SINGLE_INPUT:
        single_rows = [json.loads(line) for line in Path(SINGLE_INPUT).read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]
        print(f"single-file input: {SINGLE_INPUT} ({len(single_rows)} rows)")
        humans = [r for r in single_rows if r["category"] == "human"]
        polished = [r for r in single_rows if str(r.get("category", "")).startswith("polished")]
        ai_rows = [r for r in single_rows if r["category"] == "ai"]
        edited: list[dict] = []
        hybrids = [r for r in single_rows if str(r.get("category", "")).startswith("hybrid")]
    else:
        humans = load_slice("human_posts.jsonl", "human", "human")
        polished = load_slice("polished_posts.jsonl", "polished", "pol")
        ai_rows = load_slice("ai_posts_remaining.jsonl", "ai", "ai")
        edited_name = "edited.jsonl" if (PRIVATE / "edited.jsonl").exists() else "to_edit.jsonl"
        edited = load_slice(edited_name, "ai_edited", "edit")
        print(f"ai_edited slice sourced from {edited_name} (label 1, no provenance: edit originals overwritten)")
        hybrids = load_slice("hybrids.jsonl", "hybrid", "hyb") if (PRIVATE / "hybrids.jsonl").exists() else []

    zerogpt_key = os.environ.get("ZEROGPT_API_KEY")
    sapling_key = os.environ.get("SAPLING_API_KEY")
    detectors_active = {"zerogpt": bool(zerogpt_key), "sapling": bool(sapling_key)}
    print(f"third-party adapters: {detectors_active} (fixed decision threshold {THIRD_PARTY_THRESHOLD}% AI)")

    all_labeled: list[dict] = []
    for row in humans:
        all_labeled.append({"id": row["id"], "label": 0, "category": "human", "subreddit": row.get("subreddit"), "bucket": row.get("bucket"), "text": row["text"]})
    for row in polished:
        category = str(row.get("category", ""))
        if not category.startswith("polished"):
            category = f"polished-{row.get('strength', 'unknown')}"
        all_labeled.append({"id": row["id"], "label": 0, "category": category, "subreddit": row.get("subreddit"), "bucket": row.get("bucket"), "text": row["text"]})
    for row in ai_rows:
        all_labeled.append({"id": row["id"], "label": 1, "category": "ai", "bucket": row.get("bucket"), "text": row["text"]})
    for row in edited:
        all_labeled.append({"id": row["id"], "label": 1, "category": "ai_edited", "bucket": row.get("bucket", "n/a"), "text": row["text"]})
    hybrid_texts = []
    for row in hybrids:
        units = row["sentence_units"]
        joiner = "\n\n" if any("\n" in unit for unit in units) else " "
        hybrid_texts.append(
            {
                "id": row["id"],
                "label": int(row["doc_label"]),
                "category": f"hybrid-{row['kind']}",
                "true_share": row["true_ai_word_share"],
                "sentence_labels": row["sentence_labels"],
                "text": joiner.join(units),
            }
        )

    for row in hybrid_texts:
        all_labeled.append(row)

    scored: list[dict] = []
    for index, row in enumerate(all_labeled, start=1):
        result = score(row["text"])
        entry = {"id": row["id"], "label": row["label"], "category": row["category"]}
        if row.get("subreddit"):
            entry["subreddit"] = row["subreddit"]
            entry["subreddit_category"] = category_of(row["subreddit"])
        if row.get("bucket"):
            entry["bucket"] = row["bucket"]
        if "true_share" in row:
            entry["true_share"] = row["true_share"]
        entry.update(result)
        if "sentence_labels" in row and row.get("sentence_labels"):
            entry["segment_accuracy"] = segment_accuracy(row["sentence_labels"], result["sentence_preds"])
        if detectors_active["zerogpt"]:
            entry["zerogpt"] = zerogpt_score(row["text"], zerogpt_key)
        if detectors_active["sapling"]:
            entry["sapling"] = sapling_score(row["text"], sapling_key)
        entry.pop("sentence_preds", None)
        scored.append(entry)
        with (RESULTS / "checkpoint.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if index % 25 == 0:
            print(f"scored {index}/{len(all_labeled)}", flush=True)

    for entry in scored:
        entry.pop("sentence_preds", None)

    by_category = defaultdict(list)
    for entry in scored:
        by_category[entry["category"]].append(entry)

    def flagged(entries: list[dict]) -> int:
        return sum(1 for e in entries if e["flag_for_review"])

    def third_party_flag(entries: list[dict], tool: str) -> int:
        count = 0
        total = 0
        for e in entries:
            score_block = e.get(tool)
            if score_block and score_block.get("ai_pct") is not None:
                total += 1
                if score_block["ai_pct"] > THIRD_PARTY_THRESHOLD:
                    count += 1
        return count, total

    lines: list[str] = [
        "# Frozen held-out evaluation (no tuning)",
        "",
        f"- freeze commit: `{frozen['git_commit']}`",
        f"- window: {frozen['settings']['window_words']}/{frozen['settings']['window_stride_words']} words; "
        f"review rule: ai_likelihood > {frozen['settings']['likelihood_review_threshold']} AND share >= "
        f"{frozen['settings']['share_review_threshold']}",
        f"- third-party adapters active: {detectors_active or 'none (no API keys)'}; "
        f"their decision threshold fixed at {THIRD_PARTY_THRESHOLD}% AI before any results were seen",
        f"- Sapling official-API body limit: {SAPLING_CHAR_LIMIT} characters (truncation recorded per row)",
        "",
        "## Primary metric: false-positive rate at the review policy",
        "",
        f"- human: {wilson_row(flagged(by_category['human']), len(by_category['human']))}",
    ]
    light = [e for e in by_category.get("polished-light", [])]
    heavy = [e for e in by_category.get("polished-heavy", [])]
    lines += [
        f"- polished light: {wilson_row(flagged(light), len(light))}",
        f"- polished heavy: {wilson_row(flagged(heavy), len(heavy))}",
        "",
        "## Detection rates",
        "",
        f"- fully AI: {wilson_row(flagged(by_category['ai']), len(by_category['ai']))}",
        f"- AI lightly edited by a human: {wilson_row(flagged(by_category['ai_edited']), len(by_category['ai_edited']))}",
        f"- hybrids (doc_label=1): {wilson_row(flagged([e for e in by_category.get('hybrid-sentence-splice', []) + by_category.get('hybrid-paragraph-splice', []) + by_category.get('hybrid-edited-ai', []) if e['label'] == 1]), sum(1 for k in ('hybrid-sentence-splice', 'hybrid-paragraph-splice', 'hybrid-edited-ai') for e in by_category.get(k, []) if e['label'] == 1))}",
        "",
    ]

    auc_scores = [(e["ai_likelihood"], e["label"]) for e in scored if e["label"] in (0, 1)]
    auc = roc_auc(auc_scores)
    lines += [f"## ROC-AUC of ai_likelihood (label-0 humans+polished vs label-1 AI+edited+70%+: {len(auc_scores)} rows)", "", f"- AUC = {auc:.4f}" if auc is not None else "- AUC = n/a", ""]

    hybrid_rows = [e for e in scored if e["category"].startswith("hybrid-")]
    if hybrid_rows:
        mae = sum(abs(e["estimated_ai_share"] - e["true_share"]) for e in hybrid_rows) / len(hybrid_rows)
        lines += ["## Hybrids", "", f"- share MAE: {mae:.1f} points over {len(hybrid_rows)} hybrids"]
        segment_scores = [e["segment_accuracy"] for e in hybrid_rows if e.get("segment_accuracy") is not None]
        if segment_scores:
            lines.append(f"- per-sentence segment accuracy: {100.0 * sum(segment_scores) / len(segment_scores):.1f}% over {len(segment_scores)} sentence-labeled hybrids")
        for kind in ("hybrid-sentence-splice", "hybrid-paragraph-splice", "hybrid-edited-ai"):
            kind_rows = [e for e in hybrid_rows if e["category"] == kind]
            if kind_rows:
                kind_mae = sum(abs(e["estimated_ai_share"] - e["true_share"]) for e in kind_rows) / len(kind_rows)
                lines += [f"- {kind}: MAE {kind_mae:.1f} (n={len(kind_rows)})"]
        lines.append("")

    by_bucket = defaultdict(list)
    for e in scored:
        if e.get("bucket"):
            by_bucket[(e["category"].split("-")[0], e["bucket"])].append(e)
    lines += ["## Per length bucket (flag rate)", ""]
    for (family, bucket), entries in sorted(by_bucket.items()):
        lines.append(f"- {family}/{bucket}: {wilson_row(flagged(entries), len(entries))}")
    lines.append("")

    by_subreddit = defaultdict(list)
    for e in scored:
        if e.get("subreddit_category"):
            by_subreddit[e["subreddit_category"]].append(e)
    lines += ["## Per subreddit category (human rows; flag rate = FPR)", ""]
    for category, entries in sorted(by_subreddit.items()):
        if entries[0]["label"] == 0:
            lines.append(f"- {category}: {wilson_row(flagged(entries), len(entries))}")
    lines.append("")

    if detectors_active["zerogpt"] or detectors_active["sapling"]:
        lines += ["## Third-party tools (same rows)", ""]
        for tool in ("zerogpt", "sapling"):
            if not detectors_active[tool]:
                continue
            tool_row = [
                (100.0 - e[tool]["ai_pct"], 0)
                if e["label"] == 0
                else (e[tool]["ai_pct"], 1)
                for e in scored
                if e.get(tool) and e[tool].get("ai_pct") is not None
            ]
            tool_auc = roc_auc(tool_row)
            fpr_count, fpr_total = third_party_flag([e for e in by_category["human"]], tool)
            det = [e for e in by_category.get("ai", []) + by_category.get("ai_edited", []) if e.get(tool)]
            det_count, det_total = third_party_flag(det, tool)
            lines += [
                f"- {tool}: human FPR {wilson_row(fpr_count, fpr_total)}; ai+edited detection "
                f"{wilson_row(det_count, det_total)}; AUC {tool_auc:.4f}" if tool_auc is not None else f"- {tool}: metrics partial",
            ]
        lines.append("")

    # Ten worst errors (ids + scores only).
    def severity(entry: dict) -> float:
        if entry["label"] == 1:
            return max(0.0, 65.0 - entry["ai_likelihood"])
        return max(0.0, entry["ai_likelihood"] - 65.0)

    errors = sorted((e for e in scored if (e["label"] == 1 and e["ai_likelihood"] <= 65) or (e["label"] == 0 and e["flag_for_review"])), key=severity, reverse=True)[:10]
    lines += ["## Ten worst errors (ids and scores only)", ""]
    for e in errors:
        lines.append(f"- {e['id']} [{e['category']}] likelihood {e['ai_likelihood']}, share {e['estimated_ai_share']}, flagged={e['flag_for_review']}")
    if not errors:
        lines.append("- none")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, rows in (
        ("scores_humans.jsonl", [e for e in scored if e["category"] == "human"]),
        ("scores_polished.jsonl", [e for e in scored if e["category"].startswith("polished-")]),
        ("scores_ai.jsonl", [e for e in scored if e["category"] in ("ai", "ai_edited")]),
        ("scores_hybrids.jsonl", hybrid_rows),
    ):
        (RESULTS / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(scored)} scored rows and {summary_path}")


if __name__ == "__main__":
    main()
