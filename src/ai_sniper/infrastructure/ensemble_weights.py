"""Ensemble calibration parameter loading (JSON file, bootstrap defaults)."""

from __future__ import annotations

import json
from dataclasses import dataclass

_FEATURE_ORDER = ["desklib", "binoculars", "stylometry", "llm_judge"]
# Bootstrap intuition: desklib logit up = more AI (positive), binoculars up =
# more human (negative, inverted pair scale), stylometry up = more AI (trope
# density), llm_judge is a 1-5 scale centred at 3.0 so a neutral judge score
# contributes ~0: bias 6.6 absorbs 3.0 * 1.0.
_BOOTSTRAP_BIAS = 6.6
_BOOTSTRAP_WEIGHTS = {"desklib": 1.0, "binoculars": -8.0, "stylometry": 0.4, "llm_judge": 1.0}
_REQUIRED_KEYS = {"feature_order", "bias", "weights"}


@dataclass(frozen=True)
class EnsembleWeights:
    feature_order: list[str]
    bias: float
    weights: dict[str, float]


def bootstrap_weights() -> EnsembleWeights:
    return EnsembleWeights(feature_order=list(_FEATURE_ORDER), bias=_BOOTSTRAP_BIAS, weights=dict(_BOOTSTRAP_WEIGHTS))


def load_ensemble_weights(path: str) -> EnsembleWeights:
    """Read calibration parameters; unknown/missing files yield bootstrap defaults."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        return bootstrap_weights()
    except json.JSONDecodeError as error:
        raise ValueError(f"ensemble weights file {path!r} is not valid JSON: {error}") from error
    return _parse(raw, source=path)


def _parse(raw: object, source: str) -> EnsembleWeights:
    if not isinstance(raw, dict):
        raise ValueError(f"ensemble weights file {source!r} must contain a JSON object")
    unexpected = set(raw) - _REQUIRED_KEYS
    if unexpected:
        raise ValueError(f"ensemble weights file {source!r} has unknown keys: {sorted(unexpected)}")
    missing = _REQUIRED_KEYS - set(raw)
    if missing:
        raise ValueError(f"ensemble weights file {source!r} is missing keys: {sorted(missing)}")

    feature_order = raw["feature_order"]
    if not isinstance(feature_order, list) or not all(isinstance(name, str) for name in feature_order):
        raise ValueError(f"ensemble weights file {source!r}: feature_order must be a list of strings")

    bias = raw["bias"]
    if isinstance(bias, bool) or not isinstance(bias, (int, float)):
        raise ValueError(f"ensemble weights file {source!r}: bias must be a number")

    weights_raw = raw["weights"]
    if not isinstance(weights_raw, dict):
        raise ValueError(f"ensemble weights file {source!r}: weights must be an object")
    weights: dict[str, float] = {}
    for name, value in weights_raw.items():
        if not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"ensemble weights file {source!r}: weights must map feature names to numbers")
        weights[name] = float(value)

    if set(weights) != set(feature_order):
        raise ValueError(
            f"ensemble weights file {source!r}: weights keys {sorted(weights)} must match feature_order {sorted(feature_order)}"
        )
    return EnsembleWeights(feature_order=list(feature_order), bias=float(bias), weights=weights)
