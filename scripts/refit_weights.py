"""Refit ensemble weights from the persisted matrix, optionally dropping features.

Usage:
    .venv/Scripts/python.exe scripts/refit_weights.py --drop llm_judge \
        [--matrix data/calibration_matrix.jsonl] [--output config/ensemble_weights.json]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_sniper.infrastructure.calibration import (  # noqa: E402
    fit_from_matrix,
    load_matrix,
    write_ensemble_weights,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Instant weight refit from a persisted score matrix.")
    parser.add_argument("--matrix", default="data/calibration_matrix.jsonl")
    parser.add_argument("--output", default="config/ensemble_weights.json")
    parser.add_argument("--drop", nargs="*", default=[], help="feature names to exclude from the fit")
    args = parser.parse_args(argv)

    matrix, labels, feature_order = load_matrix(args.matrix)
    keep = [name for name in feature_order if name not in set(args.drop)]
    dropped = [name for name in feature_order if name in set(args.drop)]
    if not keep:
        parser.error("no features left after --drop")
    if dropped:
        print(f"dropping from fit: {dropped}")

    indices = [feature_order.index(name) for name in keep]
    rows = [[row[i] for i in indices] for row in matrix]
    report = fit_from_matrix(rows, labels, keep, cv_folds=5)
    write_ensemble_weights(report, args.output)

    print(f"features: {keep}")
    print(f"  accuracy {report.accuracy:.4f} | cv_accuracy {report.cv_accuracy:.4f} | cv_auc {report.cv_roc_auc:.4f}")
    print(f"  bias {report.bias:+.4f}")
    for name, weight in report.weights.items():
        print(f"  weight[{name:<16}]: {weight:+.4f}")
    print(f"written: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
