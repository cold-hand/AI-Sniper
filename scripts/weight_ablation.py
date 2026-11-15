"""Instant weight refit experiments from the persisted calibration matrix.

No model scoring: loads data/calibration_matrix.jsonl, fits logistic variants
over feature subsets, and reports in-sample + 5-fold CV quality plus each
variant's live prediction for the three canonical probe texts.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_sniper.infrastructure.calibration import fit_from_matrix, load_matrix  # noqa: E402

MATRIX = "data/calibration_matrix.jsonl"

# Canonical probe layer vectors (from the live fit-v4 server responses).
PROBES = {
    "capybara-gpt4": [2.633107135169698, 2.3538624992703774, 1.1186325182485712, 8.38577651977539, 0.8036616339465632, 3.0],
    "thalassa-fiction": [4.141001249024309, 3.628758374519511, 1.141162023380139, -1.13787043094635, 5.319288652084523, 4.5],
    "human-chat": [4.01608343925415, 3.94013706993904, 1.0192750576863268, -1.2182083129882812, 1.706340957203845, 1.0],
}


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + 2.718281828459045 ** (-z))


def project(matrix, keep: dict[str, int], names: list[str]):
    order = [keep[name] for name in names]
    return [[row[i] for i in order] for row in matrix]


def main() -> int:
    matrix, labels, feature_order = load_matrix(MATRIX)
    keep = {name: index for index, name in enumerate(feature_order)}

    variants: dict[str, list[str]] = {
        "all 6 (v5 baseline)": feature_order,
        "no llm_judge": [n for n in feature_order if n != "llm_judge"],
        "no judge,no ppl/cross": [n for n in feature_order if n not in ("llm_judge", "perplexity", "cross_perplexity")],
        "no judge,no binoculars": [n for n in feature_order if n not in ("llm_judge", "binoculars")],
        "core: binoc,desklib,styl": ["binoculars", "desklib", "stylometry"],
        "core+ppl": ["binoculars", "desklib", "stylometry", "perplexity"],
        "desklib+styl only": ["desklib", "stylometry"],
    }

    header = f"{'variant':<24}{'acc':>7}{'cv-acc':>8}{'cv-auc':>8}  {'capy':>6}{'thal':>6}{'chat':>7}"
    print(header)
    print("-" * len(header))
    for label, names in variants.items():
        sub_matrix = project(matrix, keep, names)
        report = fit_from_matrix(sub_matrix, labels, names, cv_folds=5)
        preds = []
        for _probe_name, vector in PROBES.items():
            full = dict(zip(feature_order, vector))
            z = report.bias + sum(report.weights[name] * full[name] for name in names)
            preds.append(100.0 * sigmoid(z))
        print(
            f"{label:<24}{report.accuracy:>7.3f}{report.cv_accuracy:>8.3f}{report.cv_roc_auc:>8.3f}  "
            + "".join(f"{p:>6.1f}" for p in preds)
        )
        print(f"    weights: {', '.join(f'{n}={w:+.3f}' for n, w in report.weights.items())} bias={report.bias:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
