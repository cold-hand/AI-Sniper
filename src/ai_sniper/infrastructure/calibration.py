"""Fit ensemble calibration weights from labeled samples (scikit-learn).

Pure infrastructure concern: reads a JSONL dataset, scores it through the
registered :class:`~ai_sniper.domain.layer1.DetectionMethod` inspectors and
fits a logistic regression whose intercept/coefficients serialize straight
into ``config/ensemble_weights.json`` for the domain scorer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate

from ai_sniper.domain.layer1 import DetectionMethod


class CalibrationError(ValueError):
    """Raised for malformed datasets or unusable fitting inputs."""


@dataclass(frozen=True)
class CalibrationSample:
    text: str
    label: int  # 0 = human, 1 = ai


@dataclass(frozen=True)
class FitReport:
    feature_order: list[str]
    bias: float
    weights: dict[str, float]
    accuracy: float
    roc_auc: float
    fpr_at_threshold: float
    n_samples: int
    n_human: int
    n_ai: int
    cv_accuracy: float = 0.0
    cv_roc_auc: float = 0.0


def load_samples(path: str) -> list[CalibrationSample]:
    """Parse ``{"text": ..., "label": 0|1}`` JSONL rows, validating each."""
    samples: list[CalibrationSample] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise CalibrationError(f"line {line_no}: invalid JSON: {error}") from error
            if not isinstance(raw, dict):
                raise CalibrationError(f"line {line_no}: expected a JSON object")
            text = raw.get("text")
            label = raw.get("label")
            if not isinstance(text, str) or not text.strip():
                raise CalibrationError(f"line {line_no}: text must be a non-empty string")
            if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                raise CalibrationError(f"line {line_no}: label must be 0 (human) or 1 (ai)")
            samples.append(CalibrationSample(text=text, label=int(label)))
    return samples


def fit_ensemble(
    samples: list[CalibrationSample],
    methods: dict[str, DetectionMethod],
    feature_order: list[str],
    cv_folds: int = 5,
    matrix_path: str | None = None,
) -> FitReport:
    """Score every sample with every feature method and fit the logistic model.

    ``cv_folds`` runs stratified K-fold cross-validation on the scored matrix
    so the report carries an out-of-sample accuracy next to the in-sample one
    (with 6 near-collinear features, in-sample accuracy alone hides unstable
    coefficient directions). ``matrix_path`` persists the scored matrix, which
    makes weight-only refits instant via :func:`fit_from_matrix`.
    """
    if not feature_order:
        raise CalibrationError("feature list must not be empty")
    if not samples:
        raise CalibrationError("no calibration samples provided")
    missing = [name for name in feature_order if name not in methods]
    if missing:
        raise CalibrationError(f"feature(s) {missing} have no registered method")
    if len({sample.label for sample in samples}) < 2:
        raise CalibrationError("calibration data must include both classes (0=human, 1=ai)")

    matrix = []
    labels: list[int] = []
    for sample in samples:
        matrix.append([methods[name].inspect(sample.text) for name in feature_order])
        labels.append(sample.label)

    if matrix_path:
        target = Path(matrix_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"feature_order": list(feature_order)}) + "\n")
            for index, (row, label) in enumerate(zip(matrix, labels)):
                handle.write(json.dumps({"index": index, "label": label, "features": row}) + "\n")

    return _fit_arrays(matrix, labels, feature_order, cv_folds=cv_folds, n_samples=len(samples))


def load_matrix(path: str) -> tuple[list[list[float]], list[int], list[str]]:
    """Load a matrix persisted by :func:`fit_ensemble` (header + index rows)."""
    header: dict | None = None
    matrix: list[list[float]] = []
    labels: list[int] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            if line_no == 1:
                if not isinstance(raw, dict) or "feature_order" not in raw:
                    raise CalibrationError(f"{path}: missing feature_order header line")
                header = raw
                continue
            features = raw.get("features")
            if not isinstance(features, list) or raw.get("label") not in (0, 1):
                raise CalibrationError(f"{path} line {line_no}: malformed matrix row")
            matrix.append([float(value) for value in features])
            labels.append(int(raw["label"]))
    if header is None or not matrix:
        raise CalibrationError(f"{path}: empty matrix file")
    return matrix, labels, list(header["feature_order"])


def fit_from_matrix(
    matrix: list[list[float]],
    labels: list[int],
    feature_order: list[str],
    cv_folds: int = 5,
) -> FitReport:
    """Fit weights directly from a previously persisted score matrix."""
    if not feature_order:
        raise CalibrationError("feature list must not be empty")
    if not matrix:
        raise CalibrationError("no matrix rows provided")
    return _fit_arrays(matrix, labels, feature_order, cv_folds=cv_folds, n_samples=len(matrix))


def _fit_arrays(
    matrix: list[list[float]],
    labels: list[int],
    feature_order: list[str],
    *,
    cv_folds: int,
    n_samples: int,
) -> FitReport:
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(matrix, labels)

    y = np.asarray(labels)
    proba = model.predict_proba(matrix)[:, 1]
    preds = (proba >= 0.5).astype(int)
    accuracy = float(np.mean(preds == y))
    roc_auc = float(roc_auc_score(y, proba))
    false_positives = int(np.sum((preds == 1) & (y == 0)))
    true_negatives = int(np.sum((preds == 0) & (y == 0)))
    fpr = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) else 0.0

    cv_accuracy = 0.0
    cv_roc_auc = 0.0
    if cv_folds >= 2:
        class_counts = np.bincount(np.asarray(labels))
        # A fold split of k needs at least k members in every class; clamp so
        # tiny datasets still get out-of-sample estimates instead of blowing up.
        smallest_class = int(class_counts[class_counts > 0].min()) if class_counts.size else 0
        if smallest_class >= 2:
            cv = cross_validate(
                LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
                np.asarray(matrix),
                y,
                cv=min(int(cv_folds), smallest_class),
                scoring=("accuracy", "roc_auc"),
            )
            cv_accuracy = float(np.mean(cv["test_accuracy"]))
            cv_roc_auc = float(np.mean(cv["test_roc_auc"]))

    weights = {name: float(coef) for name, coef in zip(feature_order, model.coef_[0])}
    return FitReport(
        feature_order=list(feature_order),
        bias=float(model.intercept_[0]),
        weights=weights,
        accuracy=accuracy,
        roc_auc=roc_auc,
        fpr_at_threshold=fpr,
        n_samples=n_samples,
        n_human=int(np.sum(y == 0)),
        n_ai=int(np.sum(y == 1)),
        cv_accuracy=cv_accuracy,
        cv_roc_auc=cv_roc_auc,
    )


def write_ensemble_weights(report: FitReport, path: str) -> None:
    """Write the calibrated parameters in the container's expected schema."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_order": report.feature_order,
        "bias": report.bias,
        "weights": report.weights,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


SEGMENT_FEATURE = "desklib_logit"


def fit_segment_calibrator(rows: list[tuple[float, int]], path: str, cv_folds: int = 5) -> FitReport:
    """Fit P(window is AI) from raw desklib window logits (one-feature logistic)."""
    matrix = [[float(logit)] for logit, _label in rows]
    labels = [int(label) for _logit, label in rows]
    if len({label for label in labels}) < 2:
        raise CalibrationError("segment calibration needs both classes (0=human, 1=ai windows)")
    report = _fit_arrays(matrix, labels, [SEGMENT_FEATURE], cv_folds=cv_folds, n_samples=len(rows))
    write_ensemble_weights(report, path)
    return report


def load_segment_weights(path: str) -> tuple[float, float]:
    """Read (bias, weight) for the desklib_logit segment calibrator."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = payload.get("weights", {})
    if payload.get("feature_order") != [SEGMENT_FEATURE] or SEGMENT_FEATURE not in weights:
        raise CalibrationError(f"{path}: expected a single-feature {SEGMENT_FEATURE!r} calibration")
    return float(payload["bias"]), float(weights[SEGMENT_FEATURE])
