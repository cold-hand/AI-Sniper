import json

import pytest

from ai_sniper.infrastructure.calibration import (
    CalibrationError,
    CalibrationSample,
    FitReport,
    fit_ensemble,
    fit_from_matrix,
    load_matrix,
    load_samples,
    write_ensemble_weights,
)
from ai_sniper.infrastructure.ensemble_weights import load_ensemble_weights

FEATURE_ORDER = ["desklib", "binoculars"]


class FakeMethod:
    """Deterministic per-sample scores: label -> score map."""

    def __init__(self, by_label: dict[int, float]) -> None:
        self._by_label = by_label
        self.calls: list[str] = []

    def inspect(self, text: str) -> float:
        self.calls.append(text)
        return self._by_label[int(text)]


def make_methods():
    # Separable design: AI (label 1) -> desklib +2, binoculars 1.0.
    # Human (label 0) -> desklib -2, binoculars 1.4.
    return {
        "desklib": FakeMethod({1: 2.0, 0: -2.0}),
        "binoculars": FakeMethod({1: 1.0, 0: 1.4}),
    }


def make_samples(n_ai: int = 3, n_human: int = 3) -> list[CalibrationSample]:
    samples: list[CalibrationSample] = []
    for _ in range(n_ai):
        samples.append(CalibrationSample(text="1", label=1))  # label drives the fake methods
    for _ in range(n_human):
        samples.append(CalibrationSample(text="0", label=0))
    return samples


def test_load_samples_parses_jsonl(tmp_path):
    path = tmp_path / "calibration.jsonl"
    path.write_text(
        json.dumps({"text": "human one", "label": 0})
        + "\n"
        + json.dumps({"text": "ai one", "label": 1})
        + "\n"
    )
    samples = load_samples(str(path))
    assert [(s.text, s.label) for s in samples] == [("human one", 0), ("ai one", 1)]


def test_load_samples_validates_rows(tmp_path):
    bad_payloads = [
        '{"text": "x", "label": 2}',          # label outside {0, 1}
        '{"text": "", "label": 0}',           # empty text
        '{"text": "x"}',                       # missing label
        '{"label": 1}',                        # missing text
        '{"text": 5, "label": 0}',             # non-string text
        'not json at all',                     # invalid json
    ]
    for payload in bad_payloads:
        path = tmp_path / "calibration.jsonl"
        path.write_text(payload)
        with pytest.raises(CalibrationError):
            load_samples(str(path))


def test_fit_ensemble_recovers_separation_direction():
    methods = make_methods()
    report = fit_ensemble(samples=make_samples(), methods=methods, feature_order=FEATURE_ORDER)

    assert isinstance(report, FitReport)
    assert report.feature_order == FEATURE_ORDER
    assert report.weights["desklib"] > 0
    assert report.weights["binoculars"] < 0
    assert report.accuracy == pytest.approx(1.0)
    assert report.roc_auc == pytest.approx(1.0)
    assert report.fpr_at_threshold == 0.0
    assert report.n_samples == 6
    assert report.n_ai == 3
    assert report.n_human == 3


def test_fit_ensemble_scores_every_sample_once_per_feature():
    methods = make_methods()
    samples = make_samples()
    fit_ensemble(samples=samples, methods=methods, feature_order=FEATURE_ORDER)
    assert methods["desklib"].calls == [s.text for s in samples]
    assert methods["binoculars"].calls == [s.text for s in samples]


def test_fit_requires_both_classes():
    methods = make_methods()
    samples = [CalibrationSample(text="1", label=1), CalibrationSample(text="1", label=1)]
    with pytest.raises(CalibrationError, match="both"):
        fit_ensemble(samples=samples, methods=methods, feature_order=FEATURE_ORDER)


def test_fit_requires_samples():
    methods = make_methods()
    with pytest.raises(CalibrationError):
        fit_ensemble(samples=[], methods=methods, feature_order=FEATURE_ORDER)


def test_fit_requires_features():
    with pytest.raises(CalibrationError, match="feature"):
        fit_ensemble(samples=make_samples(), methods=make_methods(), feature_order=[])


def test_fit_requires_registered_features():
    with pytest.raises(CalibrationError, match="ghost"):
        fit_ensemble(samples=make_samples(), methods=make_methods(), feature_order=["desklib", "ghost"])


def test_write_ensemble_weights_round_trips(tmp_path):
    report = fit_ensemble(samples=make_samples(), methods=make_methods(), feature_order=FEATURE_ORDER)

    path = tmp_path / "out" / "ensemble_weights.json"
    write_ensemble_weights(report, str(path))

    loaded = load_ensemble_weights(str(path))
    assert loaded.feature_order == FEATURE_ORDER
    assert loaded.bias == report.bias
    assert loaded.weights == report.weights


def test_fit_ensemble_cross_validates():
    report = fit_ensemble(samples=make_samples(), methods=make_methods(), feature_order=FEATURE_ORDER, cv_folds=2)
    assert 0.5 <= report.cv_accuracy <= 1.0
    assert 0.5 <= report.cv_roc_auc <= 1.0
    assert report.cv_accuracy == pytest.approx(1.0, abs=0.2)


def test_fit_ensemble_persists_matrix(tmp_path):
    matrix_path = tmp_path / "matrix.jsonl"
    fit_ensemble(
        samples=make_samples(),
        methods=make_methods(),
        feature_order=FEATURE_ORDER,
        matrix_path=str(matrix_path),
    )
    lines = [line for line in matrix_path.read_text(encoding="utf-8").strip().splitlines() if line.strip()]
    header = json.loads(lines[0])
    assert header["feature_order"] == FEATURE_ORDER
    rows = [json.loads(line) for line in lines[1:]]
    assert len(rows) == 6
    assert rows[0] == {"index": 0, "label": 1, "features": [2.0, 1.0]}
    assert rows[5] == {"index": 5, "label": 0, "features": [-2.0, 1.4]}


def test_load_and_refit_matrix_reproduces_weights(tmp_path):
    matrix_path = tmp_path / "matrix.jsonl"
    first = fit_ensemble(
        samples=make_samples(),
        methods=make_methods(),
        feature_order=FEATURE_ORDER,
        cv_folds=0,
        matrix_path=str(matrix_path),
    )
    matrix, labels, feature_order = load_matrix(str(matrix_path))
    second = fit_from_matrix(matrix, labels, feature_order, cv_folds=0)
    assert second.weights == first.weights
    assert second.bias == pytest.approx(first.bias)
    assert second.accuracy == pytest.approx(first.accuracy)
