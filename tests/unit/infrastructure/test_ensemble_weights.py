import json

import pytest

from ai_sniper.infrastructure.ensemble_weights import EnsembleWeights, bootstrap_weights, load_ensemble_weights

BOOTSTRAP_PATH = "config/ensemble_weights.json"


def test_loads_feature_order_weights_and_bias(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(
        json.dumps(
            {
                "feature_order": ["desklib", "binoculars"],
                "bias": 9.6,
                "weights": {"desklib": 1.0, "binoculars": -8.0},
            }
        )
    )
    weights = load_ensemble_weights(str(path))
    assert weights == EnsembleWeights(
        feature_order=["desklib", "binoculars"],
        bias=9.6,
        weights={"desklib": 1.0, "binoculars": -8.0},
    )


def test_missing_file_returns_bootstrap_defaults(tmp_path):
    weights = load_ensemble_weights(str(tmp_path / "absent.json"))
    assert weights.feature_order == ["desklib", "binoculars", "stylometry", "llm_judge"]
    assert weights.weights["desklib"] > 0
    assert weights.weights["binoculars"] < 0
    assert weights.weights["stylometry"] > 0
    assert weights.weights["llm_judge"] > 0
    assert isinstance(weights.bias, float)


def test_bootstrap_weights_are_positive_for_layer_3_features():
    weights = bootstrap_weights()
    assert weights.feature_order[-2:] == ["stylometry", "llm_judge"]
    assert weights.weights["stylometry"] > 0
    assert weights.weights["llm_judge"] > 0


def test_malformed_json_raises(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text("{not json")
    with pytest.raises(ValueError):
        load_ensemble_weights(str(path))


def test_schema_violations_raise(tmp_path):
    for payload in (
        {"weights": {"desklib": 1.0}, "bias": 1.0},
        {"feature_order": ["desklib"], "bias": 1.0},
        {"feature_order": ["desklib"], "weights": {"desklib": 1.0}, "bias": "nan"},
        {"feature_order": ["desklib"], "weights": {"desklib": 1.0}, "bias": 1.0, "extra_feat": 1},
        {"feature_order": ["desklib"], "weights": {"desklib": 1.0, "other": 2.0}, "bias": 1.0},
        {"feature_order": ["desklib"], "weights": {1.0: 2.0}, "bias": 1.0},
    ):
        path = tmp_path / "weights.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            load_ensemble_weights(str(path))


def test_bias_only_weights_are_valid(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"feature_order": [], "bias": 3.0, "weights": {}}))
    assert load_ensemble_weights(str(path)).bias == 3.0
