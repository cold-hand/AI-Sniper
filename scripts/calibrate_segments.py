"""Fit the segment calibrator: desklib window logit -> P(window is AI).

Windows come from the layer-4 splitter; labels come from per-sentence
provenance in data/calibration_layer4.jsonl (window label = its AI word share
>= 0.5; the exact share is recorded for analysis). Desklib logits run through
one batched forward per chunk. Output: SEGMENT_CALIBRATION_PATH (default
config/segment_calibration.json) + data/segment_windows.jsonl for analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_sniper.domain.layer4.windows import build_windows, split_sentences  # noqa: E402
from ai_sniper.infrastructure.calibration import fit_segment_calibrator  # noqa: E402
from ai_sniper.infrastructure.config import Settings  # noqa: E402
from ai_sniper.infrastructure.huggingface.loading import resolve_device  # noqa: E402
from ai_sniper.infrastructure.layer2 import (  # noqa: E402
    DesklibTorchModel,
    load_desklib_model,
    load_desklib_tokenizer,
)

DATA_PATH = Path("data/calibration_layer4.jsonl")
DETAIL_PATH = Path("data/segment_windows.jsonl")
DESKLIB_PAD_TOKEN_ID = 0  # desklib/ai-text-detector-v1.01 config pad_token_id
SEGMENT_FEATURE_LABEL = "desklib_logit"
BATCH = 32


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fit the segment calibrator on windowed hybrid data.")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--output", default=None, help="segment calibration json (default from SEGMENT_CALIBRATION_PATH)")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    output_path = args.output or settings.segment_calibration_path

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if not rows:
        raise SystemExit(f"no rows in {args.data}; run build_hybrid_samples.py --layer4-only first")

    print(f"building windows for {len(rows)} rows...", flush=True)
    window_jobs: list[dict] = []
    for row in rows:
        sentences = split_sentences(row["text"])
        labels = row.get("sentence_labels") or []
        if len(labels) != len(sentences):
            print(f"  skip {row['id']}: provenance {len(labels)} != sentences {len(sentences)}", flush=True)
            continue
        windows = build_windows(sentences, window_words=settings.window_words, stride_words=settings.window_stride_words)
        for window in windows:
            piece = sentences[window.start : window.end]
            ai_words = sum(sentence.words for sentence, label in zip(piece, labels[window.start : window.end]) if label == 1)
            share = ai_words / window.words if window.words else 0.0
            window_jobs.append({"id": row["id"], "share": round(share, 4), "label": int(share >= 0.5), "text": window.text, "words": window.words})

    print(f"windows: {len(window_jobs)} (ai={sum(job['label'] for job in window_jobs)})", flush=True)

    device = resolve_device(settings.device)
    tokenizer = load_desklib_tokenizer(settings.desklib_model, cache_dir=settings.hf_cache_dir)
    model = DesklibTorchModel(
        module=load_desklib_model(settings.desklib_model, device=device, cache_dir=settings.hf_cache_dir),
        pad_token_id=DESKLIB_PAD_TOKEN_ID,
        device=device,
    )

    scored = 0
    with DETAIL_PATH.open("w", encoding="utf-8") as detail_handle:
        for start in range(0, len(window_jobs), BATCH):
            chunk = window_jobs[start : start + BATCH]
            token_rows = []
            attention_rows = []
            for job in chunk:
                token_ids = tokenizer.encode(job["text"])
                if not token_ids:
                    token_ids = [DESKLIB_PAD_TOKEN_ID]
                token_rows.append(token_ids[: settings.desklib_max_tokens])
                attention_rows.append([1] * len(token_rows[-1]))
            logits = model.logits_for(token_rows, attention_rows)
            for job, logit in zip(chunk, logits):
                job["logit"] = logit
                detail_handle.write(json.dumps(job, ensure_ascii=False) + "\n")
                scored += 1
            print(f"  scored {scored}/{len(window_jobs)} windows", flush=True)

    fit_rows = [(job["logit"], job["label"]) for job in window_jobs]
    report = fit_segment_calibrator(fit_rows, output_path, cv_folds=5)
    print("\n=== segment fit report ===", flush=True)
    print(f"  accuracy            : {report.accuracy:.4f}", flush=True)
    print(f"  cv accuracy (5-fold): {report.cv_accuracy:.4f}", flush=True)
    print(f"  cv roc_auc (5-fold) : {report.cv_roc_auc:.4f}", flush=True)
    print(f"  bias                : {report.bias:+.4f}", flush=True)
    print(f"  weight[{SEGMENT_FEATURE_LABEL}] : {report.weights.get('desklib_logit', 0.0):+.4f}", flush=True)
    print(f"written: {Path(output_path).resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
