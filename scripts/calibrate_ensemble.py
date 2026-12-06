"""CLI: score a labeled dataset and write calibrated ensemble weights.

Usage:
    .venv/Scripts/python.exe scripts/calibrate_ensemble.py \
        --input data/calibration.jsonl --output config/ensemble_weights.json

Reads JSONL rows of ``{"text": ..., "label": 0|1}`` (0 = human, 1 = ai),
scores each through the registered layer inspectors, fits a scikit-learn
LogisticRegression (L2) on the raw layer floats, evaluates accuracy /
ROC-AUC / false-positive rate and writes the calibrated bias + weights for
the domain :class:`~ai_sniper.domain.ensemble.LogisticEnsembleScorer`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402

from ai_sniper.infrastructure import Container, Settings  # noqa: E402
from ai_sniper.infrastructure.calibration import (  # noqa: E402
    CalibrationError,
    fit_ensemble,
    fit_from_matrix,
    load_matrix,
    load_segment_weights,
    load_samples,
    write_ensemble_weights,
)
from ai_sniper.infrastructure.method_registry import UnknownMethodError  # noqa: E402

DEFAULT_INPUT = "data/calibration.jsonl"
DEFAULT_OUTPUT = "config/ensemble_weights.json"
DOCUMENT_FEATURES = [
    "window_logit_mean",
    "window_logit_p90",
    "window_logit_std",
    "estimated_ai_share",
    "binoculars",
    "stylometry",
    "llm_judge",
    "llm_judge_specificity",
]
DOCUMENT_FEATURES_V4 = DOCUMENT_FEATURES + ["zerogpt"]


def load_zerogpt_scores(path: Path) -> dict[str, float]:
    """ZeroGPT feature vectors keyed by `zl4-<layer4 row id>` (or any prefix).

    Tolerates later duplicate rows for the same id: the latest scored record
    wins, error-only duplicates lose to any earlier scored one."""
    scores: dict[str, float] = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("zerogpt") is None:
            continue
        scores[rec["id"]] = float(rec["zerogpt"])  # last scored record wins
    if not scores:
        raise CalibrationError(f"no scored zerogpt rows in {path}")
    return scores


def document_fit(args, layer4_path: Path, output_path: Path) -> int:
    """Fit the policy-aligned document model on layer-4 features."""
    from ai_sniper.domain.layer4.method import WindowedDetectionMethod
    from ai_sniper.infrastructure.layer2.windowed_desklib import WindowedDesklibMethod

    rows = [json.loads(line) for line in open(layer4_path, encoding="utf-8") if line.strip()]
    labeled = [row for row in rows if row.get("label") in (0, 1)]
    if not labeled:
        raise CalibrationError(f"no policy-labeled rows in {layer4_path}; run build_hybrid_samples.py --layer4-only")

    settings = Settings.from_env()
    container = Container(settings)
    print(f"provider={settings.layer1_provider} device={settings.device or 'auto'}", flush=True)
    print("building container (loads models as singletons)...", flush=True)
    container.build()
    desklib_tokenizer, desklib_torch = container.desklib_scoring_parts

    try:
        segment_bias, segment_weight = load_segment_weights(settings.segment_calibration_path)
        print(f"segment calibrator: bias={segment_bias:+.4f} weight={segment_weight:+.4f}", flush=True)
    except FileNotFoundError:
        raise CalibrationError(
            f"{settings.segment_calibration_path} missing - run scripts/calibrate_segments.py first"
        ) from None

    selection = stratified_subset(labeled, args.max_rows)
    print(f"training rows: {len(selection)} of {len(labeled)} (stratified cap {args.max_rows or 'none'})", flush=True)

    zg_scores: dict[str, float] | None = None
    feature_names = DOCUMENT_FEATURES
    if getattr(args, "zerogpt_scores", None):
        zg_scores = load_zerogpt_scores(Path(args.zerogpt_scores))
        feature_names = DOCUMENT_FEATURES_V4
        print(f"zerogpt feature: {len(zg_scores)} pre-scored rows joined by id", flush=True)

    windowed = WindowedDesklibMethod(
        tokenizer=desklib_tokenizer,
        model=desklib_torch,
        segment_bias=segment_bias,
        segment_weight=segment_weight,
        window_words=settings.window_words,
        stride_words=settings.window_stride_words,
    )
    methods = {}
    for name in ("binoculars", "stylometry", "llm_judge"):
        try:
            methods[name] = container.registry.get(name)
        except UnknownMethodError:
            print(f"note: {name} not registered; feature will be absent", flush=True)

    judge = methods.get("llm_judge")
    matrix: list[list[float]] = []
    labels: list[int] = []
    for row in selection:
        document = windowed.inspect_document(row["text"])
        feats = document.document_features()
        if zg_scores is not None:
            key = f"zl4-{row['id']}"
            if key not in zg_scores:
                print(f"  {row['id']}: no zerogpt score, skipped", flush=True)
                continue
            feats["zerogpt"] = zg_scores[key]
        for name in ("binoculars", "stylometry"):
            if name in methods:
                try:
                    feats[name] = methods[name].inspect(row["text"])
                except Exception:  # noqa: BLE001 - omit failing layer from this row's training vector
                    print(f"  {row['id']}: {name} failed, omitted", flush=True)
        if judge is not None and hasattr(judge, "inspect_rich"):
            try:
                score, specificity = judge.inspect_rich(row["text"])
                feats["llm_judge"], feats["llm_judge_specificity"] = score, specificity
            except Exception as error:  # noqa: BLE001
                print(f"  {row['id']}: judge failed ({str(error)[:40]}), omitted", flush=True)
        vector = [feats.get(name) for name in feature_names]
        if any(value is None for value in vector):
            print(f"  {row['id']}: incomplete feature vector, skipped", flush=True)
            continue
        matrix.append(vector)
        labels.append(int(row["label"]))
        print(
            f"  {row['id']} [{row['subtype']}]: share={feats['estimated_ai_share']:.1f}% "
            f"mean={feats['window_logit_mean']:+.2f} label={row['label']}",
            flush=True,
        )
    Path("data/document_training_matrix.jsonl").write_text(
        "".join(json.dumps({"label": label, "features": dict(zip(feature_names, row))}) + "\n" for label, row in zip(labels, matrix)),
        encoding="utf-8",
    )
    report = fit_from_matrix(matrix, labels, feature_names)
    write_ensemble_weights(report, str(output_path))

    print("\n=== document fit report ===", flush=True)
    print(f"  accuracy            : {report.accuracy:.4f}", flush=True)
    print(f"  roc_auc             : {report.roc_auc:.4f}", flush=True)
    print(f"  cv accuracy (5-fold): {report.cv_accuracy:.4f}", flush=True)
    print(f"  cv roc_auc (5-fold) : {report.cv_roc_auc:.4f}", flush=True)
    print(f"  samples (human/ai): {report.n_human} / {report.n_ai}", flush=True)
    print(f"  bias                : {report.bias:.4f}", flush=True)
    for name, weight in report.weights.items():
        print(f"  weight[{name:<22}] : {weight:+.4f}", flush=True)
    print(f"\nwritten: {output_path.resolve()}", flush=True)
    return 0


def stratified_subset(rows: list[dict], cap: int | None) -> list[dict]:
    """Interleave subtypes so the cap keeps every policy class represented."""
    if not cap:
        return list(rows)
    by_subtype: dict[str, list[dict]] = {}
    for row in rows:
        by_subtype.setdefault(row["subtype"], []).append(row)
    order = sorted(by_subtype)
    picked: list[dict] = []
    round_index = 0
    while len(picked) < cap:
        added = False
        for subtype in order:
            bucket = by_subtype[subtype]
            if round_index < len(bucket):
                picked.append(bucket[round_index])
                added = True
                if len(picked) >= cap:
                    return picked
        if not added:
            break
        round_index += 1
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate the layer ensemble (logistic regression).")
    parser.add_argument("--input", default=DEFAULT_INPUT, help=f"JSONL dataset (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"weights JSON (default: {DEFAULT_OUTPUT})")
    parser.add_argument(
        "--matrix",
        default="data/calibration_matrix.jsonl",
        help="persist the scored matrix here for instant weight-only refits (empty string disables)",
    )
    parser.add_argument(
        "--load-matrix",
        default=None,
        help="skip model scoring and refit from a matrix persisted by a previous run",
    )
    parser.add_argument(
        "--document",
        action="store_true",
        help="layer-4 document model: 8 features (window aggregates via the segment "
        "calibrator + binoculars/stylometry/llm_judge/llm_judge_specificity) on the "
        "policy-labeled data/calibration_layer4.jsonl rows -> config/document_weights.json",
    )
    parser.add_argument("--layer4-data", default="data/calibration_layer4.jsonl", help="policy-labeled rows for --document")
    parser.add_argument(
        "--zerogpt-scores",
        default=None,
        help="JSONL of pre-scored ZeroGPT features (data/calibration_v3/zerogpt_v4_scores.jsonl) "
        "to add a 9th document feature joined by id (`zl4-<row id>`); omit for the 8-feature v2/v3 fit",
    )
    parser.add_argument("--max-rows", type=int, default=140, help="stratified cap on judge-costly rows for --document (0 = all)")
    args = parser.parse_args(argv)

    if args.document:
        return document_fit(args, Path(args.layer4_data), Path(args.output))

    if args.load_matrix:
        matrix, labels, feature_order = load_matrix(args.load_matrix)
        print(f"features: {feature_order}", flush=True)
        print(f"samples: {len(labels)} (loaded matrix {args.load_matrix}; scoring skipped)", flush=True)
        report = fit_from_matrix(matrix, labels, feature_order)
    else:
        settings = Settings.from_env()
        container = Container(settings)
        print(
            f"provider={settings.layer1_provider} device={settings.device or 'auto'} "
            f"load_in_4bit={settings.load_in_4bit} llm_judge={settings.enable_llm_judge}",
            flush=True,
        )
        print("building container (loads models as singletons)...", flush=True)
        container.build()

        # Fit across ALL registered inspectors - layer 3 features join when
        # registration and the judge toggle allow.
        feature_order = container.registry.names()
        print(f"features: {feature_order}", flush=True)

        samples = load_samples(args.input)
        if not samples:
            raise CalibrationError(f"no samples found in {args.input}")
        print(f"samples: {len(samples)}", flush=True)

        report = fit_ensemble(
            samples=samples,
            methods={name: container.registry.get(name) for name in feature_order},
            feature_order=feature_order,
            cv_folds=5,
            matrix_path=args.matrix or None,
        )
    write_ensemble_weights(report, args.output)

    print("\n=== fit report ===", flush=True)
    print(f"  accuracy            : {report.accuracy:.4f}", flush=True)
    print(f"  roc_auc             : {report.roc_auc:.4f}", flush=True)
    print(f"  fpr @ 0.5 threshold : {report.fpr_at_threshold:.4f}", flush=True)
    print(f"  cv accuracy (5-fold): {report.cv_accuracy:.4f}", flush=True)
    print(f"  cv roc_auc (5-fold) : {report.cv_roc_auc:.4f}", flush=True)
    print(f"  samples (human/ai)  : {report.n_human} / {report.n_ai}", flush=True)
    print(f"  bias                : {report.bias:.4f}", flush=True)
    for name, weight in report.weights.items():
        print(f"  weight[{name:<12}] : {weight:+.4f}", flush=True)
    print(f"\nwritten: {Path(args.output).resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CalibrationError as error:
        print(f"calibration failed: {error}", file=sys.stderr)
        raise
