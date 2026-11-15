import json

import pytest

from ai_sniper.infrastructure.calibration import (
    fit_segment_calibrator,
    load_segment_weights,
)


def test_fit_segment_calibrator_writes_schema(tmp_path):
    path = tmp_path / "segment_calibration.json"
    rows = [(-2.0, 0), (-1.5, 0), (1.0, 1), (2.0, 1)]
    report = fit_segment_calibrator(rows, str(path))
    assert report.weights["desklib_logit"] > 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["feature_order"] == ["desklib_logit"]
    bias, weight = load_segment_weights(str(path))
    assert (bias, weight) == (payload["bias"], payload["weights"]["desklib_logit"])


def test_fit_requires_both_classes(tmp_path):
    with pytest.raises(Exception, match="both classes"):
        fit_segment_calibrator([(-1.0, 0), (0.5, 0)], str(tmp_path / "seg.json"))


def test_load_rejects_wrong_schema(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"feature_order": ["ghost"], "bias": 0, "weights": {}}), encoding="utf-8")
    with pytest.raises(Exception, match="desklib_logit"):
        load_segment_weights(str(path))
