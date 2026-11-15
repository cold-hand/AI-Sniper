"""Layer-4 evaluation: window sweep on calibration, policy metrics on held-out.

1. Window sweep on calibration data only (WINDOW_WORDS in {60, 90, 120, 180}):
   desklib logits are cached per unique window text, fitted per size via
   fit_segment_calibrator; the size with the best CV segment accuracy wins.
2. Held-out report (data/heldout/heldout_layer4.jsonl):
   - share error vs ZeroGPT official API (needs ZERO_GPT_API_KEY; skipped if
     absent) and Sapling official API (needs SAPLING_API_KEY; note its 6k-char
     body limit).
   - segment accuracy/ROC-AUC per window on held-out provenance labels.
   - review-policy false positive rate separately for human and AI-polished
     human posts; detection rate on fully AI and AI-lightly-edited posts.
   - results by length bucket (<100 / 100-300 / >300 words).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from ai_sniper.domain.layer4.windows import build_windows, split_sentences  # noqa: E402
from ai_sniper.infrastructure.calibration import fit_segment_calibrator, load_segment_weights  # noqa: E402
from ai_sniper.infrastructure.config import Settings  # noqa: E402
from ai_sniper.infrastructure.huggingface.loading import resolve_device  # noqa: E402
from ai_sniper.infrastructure.layer2 import DesklibTorchModel, load_desklib_model, load_desklib_tokenizer  # noqa: E402

CALIBRATION_PATH = Path("data/calibration_layer4.jsonl")
HELDOUT_PATH = Path("data/heldout/heldout_layer4.jsonl")
SWEEP_SIZES = [60, 90, 120, 180]
DESKLIB_PAD_TOKEN_ID = 0
BATCH = 32


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def window_jobs(rows: list[dict], window_words: int, stride_words: int) -> list[dict]:
    jobs: list[dict] = []
    for row in rows:
        sentences = split_sentences(row["text"])
        labels = row.get("sentence_labels") or []
        if len(labels) != len(sentences):
            continue
        windows = build_windows(sentences, window_words=window_words, stride_words=stride_words)
        for window in windows:
            piece = sentences[window.start : window.end]
            ai_words = sum(s.words for s, label in zip(piece, labels[window.start : window.end]) if label == 1)
            share = ai_words / window.words if window.words else 0.0
            jobs.append({"id": row["id"], "share": share, "label": int(share >= 0.5), "text": window.text})
    return jobs


class LogitCache:
    """Desklib logits cached by whitespace-normalized window text."""

    def __init__(self, settings: Settings) -> None:
        device = resolve_device(settings.device)
        self._tokenizer = load_desklib_tokenizer(settings.desklib_model, cache_dir=settings.hf_cache_dir)
        self._model = DesklibTorchModel(
            module=load_desklib_model(settings.desklib_model, device=device, cache_dir=settings.hf_cache_dir),
            pad_token_id=DESKLIB_PAD_TOKEN_ID,
            device=device,
        )
        self._cache: dict[str, float] = {}

    def logits(self, texts: list[str]) -> list[float]:
        pending = [text for text in texts if text not in self._cache]
        unique_pending = list(dict.fromkeys(pending))
        for start in range(0, len(unique_pending), BATCH):
            chunk = unique_pending[start : start + BATCH]
            token_rows = []
            masks = []
            for text in chunk:
                token_ids = self._tokenizer.encode(text) or [DESKLIB_PAD_TOKEN_ID]
                token_rows.append(token_ids[:1024])
                masks.append([1] * len(token_rows[-1]))
            for text, logit in zip(chunk, self._model.logits_for(token_rows, masks)):
                self._cache[text] = logit
            print(f"    desklib batch scored ({len(self._cache)} cached / {len(unique_pending)} pending this pass)", flush=True)
        return [self._cache[text] for text in texts]


def sweep(settings: Settings, rows: list[dict], cache: LogitCache) -> tuple[int, list[dict]]:
    print("\n=== window-size sweep (calibration data only) ===", flush=True)
    table: list[dict] = []
    for size in SWEEP_SIZES:
        jobs = window_jobs(rows, size, stride_words=max(1, size // 2))
        logits = cache.logits([job["text"] for job in jobs])
        labels = [job["label"] for job in jobs]
        out_path = f"data/segment_calibration_w{size}.json"
        report = fit_segment_calibrator(list(zip(logits, labels)), out_path)
        accuracy = report.cv_accuracy if report.cv_accuracy else report.accuracy
        auc = report.cv_roc_auc if report.cv_roc_auc else report.roc_auc
        table.append({"window_words": size, "windows": len(jobs), "cv_accuracy": round(accuracy, 4), "cv_auc": round(auc, 4)})
        print(f"  {size:>3} words: windows={len(jobs):>5} cv_acc={accuracy:.4f} cv_auc={auc:.4f}", flush=True)
    best = max(table, key=lambda entry: (entry["cv_accuracy"], entry["cv_auc"]))
    print(f"  -> best window size: {best['window_words']} words", flush=True)
    return int(best["window_words"]), table


def official_third_party(rows: list[dict]) -> dict:
    """ZeroGPT / Sapling OFFICIAL APIs (no demo-page automation)."""
    import os

    results: dict[str, dict] = {}
    zg_key = os.environ.get("ZERO_GPT_API_KEY", "").strip()
    sapling_key = os.environ.get("SAPLING_API_KEY", "").strip()
    if not zg_key:
        print("\n(third-party) ZERO_GPT_API_KEY not set - ZeroGPT official API skipped", flush=True)
    if not sapling_key:
        print("(third-party) SAPLING_API_KEY not set - Sapling official API skipped (its free web tier also caps ~6k chars)", flush=True)

    for row in rows:
        if "true_ai_word_share" not in row:
            continue
        rid = row["id"]
        if zg_key and rid not in results:
            try:
                response = httpx.post(
                    "https://api.zerogpt.com/api/detect/detectText",
                    headers={"ApiKey": zg_key, "Content-Type": "application/json"},
                    json={"text": row["text"]},
                    timeout=60.0,
                )
                payload = response.json().get("data", {})
                fake = payload.get("fakePercentage")
                is_human = payload.get("isHuman")
                ai_pct = fake if (isinstance(fake, (int, float)) and fake > 0) else (100.0 - is_human if isinstance(is_human, (int, float)) else None)
                results.setdefault(rid, {})["zerogpt_ai_pct"] = round(ai_pct, 1) if ai_pct is not None else None
            except Exception as error:  # noqa: BLE001
                print(f"  zerogpt {rid}: {str(error)[:60]}", flush=True)
        if sapling_key and rid not in results:
            try:
                response = httpx.post(
                    "https://gw.sapling.ai/api/v1/aidetect",
                    json={"key": sapling_key, "text": row["text"][: 6000]},
                    timeout=60.0,
                )
                payload = response.json()
                score = payload.get("overall_score")
                results.setdefault(rid, {})["sapling_ai_pct"] = round(100.0 * float(score), 1) if score is not None else None
            except Exception as error:  # noqa: BLE001
                print(f"  sapling {rid}: {str(error)[:60]}", flush=True)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Layer-4 evaluation: sweep + held-out policy metrics.")
    parser.add_argument("--skip-sweep", action="store_true", help="reuse the existing config/segment_calibration.json")
    parser.add_argument("--skip-judge", action="store_true", help="skip judge features on holdout (faster)")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    calibration_rows = load_rows(CALIBRATION_PATH)
    if not HELDOUT_PATH.exists():
        raise SystemExit("data/heldout/heldout_layer4.jsonl missing; run scripts/build_heldout.py first")
    heldout_rows = load_rows(HELDOUT_PATH)
    print(f"calibration rows: {len(calibration_rows)} | held-out rows: {len(heldout_rows)}", flush=True)

    cache = LogitCache(settings)
    if args.skip_sweep:
        window_words = settings.window_words
        print(f"sweep skipped; using configured WINDOW_WORDS={window_words}", flush=True)
    else:
        window_words, table = sweep(settings, calibration_rows, cache)
        Path("data/window_sweep.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
        Path("config/window_choice.json").write_text(
            json.dumps(
                {
                    "window_words": int(window_words),
                    "stride_words": int(max(1, window_words // 2)),
                    "chosen_by": "segment cv accuracy (calibration data only, scripts/evaluate_layer4.py)",
                    "table": table,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # fit the final segment calibrator at the chosen size (calibration only)
    jobs = window_jobs(calibration_rows, window_words, max(1, window_words // 2))
    logits = cache.logits([job["text"] for job in jobs])
    fit_segment_calibrator(list(zip(logits, [job["label"] for job in jobs])), settings.segment_calibration_path)
    segment_bias, segment_weight = load_segment_weights(settings.segment_calibration_path)
    print(f"segment calibrator refit at {window_words} words (bias {segment_bias:+.3f}, weight {segment_weight:+.3f})", flush=True)

    # held-out segment metrics
    heldout_jobs = window_jobs(heldout_rows, window_words, max(1, window_words // 2))
    heldout_logits = cache.logits([job["text"] for job in heldout_jobs])

    def sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + pow(2.718281828459045, -value))
        exp_value = pow(2.718281828459045, value)
        return exp_value / (1.0 + exp_value)

    probs = [sigmoid(segment_bias + segment_weight * logit) for logit in heldout_logits]
    correct = sum(1 for job, prob in zip(heldout_jobs, probs) if int(prob >= 0.5) == job["label"])
    # ROC-AUC via rank statistics
    pairs = sorted(zip(probs, [job["label"] for job in heldout_jobs]), reverse=True)
    pos = sum(1 for _p, label in pairs if label == 1)
    neg = len(pairs) - pos
    auc = 0.5
    if pos and neg:
        rank_sum = sum(rank for rank, (_p, label) in enumerate(pairs, start=1) if label == 1)
        auc = (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
    print(
        f"\nheld-out segments: n={len(heldout_jobs)} accuracy={correct / len(heldout_jobs):.4f} auc={auc:.4f}",
        flush=True,
    )

    # document features for holdout rows via the calibrated windowed scorer
    print("\nscoring held-out documents (windows + doc layers)...", flush=True)
    from ai_sniper.infrastructure.layer2.windowed_desklib import WindowedDesklibMethod

    tokenizer, torch_model = None, None
    container = None
    try:
        from ai_sniper.infrastructure import Container

        container = Container(settings)
        container.build()
        tokenizer, torch_model = container.desklib_scoring_parts
    except Exception as error:  # noqa: BLE001
        print(f"container unavailable ({str(error)[:80]}); segment-level metrics only", flush=True)

    segment_calibration_info = {"note": "segment metrics computed separately; see logs"}
    _ = segment_calibration_info
    doc_rows: list[dict] = []
    if container is not None:
        windowed = WindowedDesklibMethod(
            tokenizer=tokenizer,
            model=torch_model,
            segment_bias=segment_bias,
            segment_weight=segment_weight,
            window_words=window_words,
            stride_words=max(1, window_words // 2),
        )
        methods = {}
        for name in ("binoculars", "stylometry", "llm_judge"):
            try:
                methods[name] = container.registry.get(name)
            except Exception:  # noqa: BLE001
                pass
        judge = methods.get("llm_judge") if not args.skip_judge else None
        for row in heldout_rows:
            document = windowed.inspect_document(row["text"])
            feats = document.document_features()
            if "binoculars" in methods:
                try:
                    feats["binoculars"] = methods["binoculars"].inspect(row["text"])
                except Exception:  # noqa: BLE001
                    pass
            if "stylometry" in methods:
                try:
                    feats["stylometry"] = methods["stylometry"].inspect(row["text"])
                except Exception:  # noqa: BLE001
                    pass
            if judge is not None and hasattr(judge, "inspect_rich"):
                try:
                    feats["llm_judge"], feats["llm_judge_specificity"] = judge.inspect_rich(row["text"])
                except Exception:  # noqa: BLE001
                    pass
            doc_rows.append({"id": row["id"], "subtype": row["subtype"], "label": row["label"], "true_share": row.get("true_ai_word_share"), "feats": feats, "text_words": len(row["text"].split())})
            print(f"  {row['id']} [{row['subtype']}]: share={document.estimated_ai_share:.1f}%", flush=True)

    # policy metrics
    from ai_sniper.domain.ensemble import LogisticEnsembleScorer

    weights_path = Path(settings.document_weights_path)
    if not weights_path.exists():
        print("\nNOTE: config/document_weights.json missing; run scripts/calibrate_ensemble.py --document before policy metrics", flush=True)
        return 0
    policy_rows = [row for row in doc_rows if row["label"] in (0, 1) and all(
        name in row["feats"] for name in ("binoculars", "stylometry", "llm_judge", "llm_judge_specificity", "estimated_ai_share")
    )]
    doc_weights = json.loads(weights_path.read_text(encoding="utf-8"))
    scorer = LogisticEnsembleScorer(bias=doc_weights["bias"], weights=doc_weights["weights"], feature_order=doc_weights["feature_order"])
    share_rows = [row for row in doc_rows if row["true_share"] is not None]
    third_party = official_third_party([row for row in heldout_rows if "true_ai_word_share" in row])
    print("\n=== policy metrics (held-out, review rule: likelihood>65 AND share>=70) ===", flush=True)
    groups: dict[str, dict[str, int]] = {}
    for row in policy_rows:
        verdict = scorer.evaluate(row["feats"])
        flagged = verdict.ai_likelihood > 65.0 and row["feats"]["estimated_ai_share"] >= settings.share_review_threshold
        group = groups.setdefault(row["subtype"], {"n": 0, "flagged": 0})
        group["n"] += 1
        group["flagged"] += int(flagged)
    for key in sorted(groups):
        n, flagged = groups[key]["n"], groups[key]["flagged"]
        rate = 100.0 * flagged / n
        role = "FALSE-POSITIVE rate" if key in ("human", "light_polish", "heavy_polish", "hybrid_75pct-human") else "detection rate"
        print(f"  {key:<22} {role:<18}: {flagged}/{n} = {rate:.1f}%", flush=True)
    if share_rows:
        errors = [abs(row["feats"]["estimated_ai_share"] - row["true_share"]) for row in share_rows]
        print(f"  share MAE (held-out hybrids n={len(errors)}): {sum(errors) / len(errors):.1f} points", flush=True)
        if third_party:
            for row in share_rows:
                extra = third_party.get(row["id"], {})
                if extra.get("zerogpt_ai_pct") is not None:
                    row["zerogpt_ai_pct"] = extra["zerogpt_ai_pct"]
                if extra.get("sapling_ai_pct") is not None:
                    row["sapling_ai_pct"] = extra["sapling_ai_pct"]
            z_errors = [abs(row["zerogpt_ai_pct"] - row["true_share"]) for row in share_rows if row.get("zerogpt_ai_pct") is not None]
            s_errors = [abs(row["sapling_ai_pct"] - row["true_share"]) for row in share_rows if row.get("sapling_ai_pct") is not None]
            if z_errors:
                print(f"  ZeroGPT official-API share MAE (n={len(z_errors)}): {sum(z_errors) / len(z_errors):.1f} points", flush=True)
            if s_errors:
                print(f"  Sapling official-API share MAE (n={len(s_errors)}): {sum(s_errors) / len(s_errors):.1f} points", flush=True)
    print("  length buckets (mean estimated share):", flush=True)
    bucket_map: dict[str, list[dict]] = {"<100": [], "100-300": [], ">300": []}
    for row in doc_rows:
        length = row.get("text_words", 0)
        key = "<100" if length < 100 else ("100-300" if length <= 300 else ">300")
        bucket_map[key].append(row)
    for key, subset in bucket_map.items():
        if subset:
            mean_share = sum(row["feats"]["estimated_ai_share"] for row in subset) / len(subset)
            print(f"    {key:>7} words: n={len(subset)} mean estimated share {mean_share:.1f}%", flush=True)
    Path("data/heldout_scores.json").write_text(json.dumps(doc_rows, indent=1) + "\n", encoding="utf-8")
    print("\nwritten: data/heldout_scores.json", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
