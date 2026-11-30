"""Build v2 splice hybrids (provenance-labeled) for the layer-4 segment refit.

Sources: TRAIN-split rows of data/calibration_v2/human_v2.jsonl and
data/calibration_v2/ai_v2_*.jsonl only - the holdout split never contributes.
Output rows follow the calibration_layer4.jsonl schema
(label = share >= 0.7, per docs the document model's policy label;
sentence_labels per unit, 1 = AI).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_hybrids import load_lenient, splice, words  # noqa: E402
import random  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/calibration_v2"
SEED = 97531
N_HYBRIDS = 72
SPLICE_TARGETS = (0.25, 0.50, 0.75)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_HYBRIDS)
    args = parser.parse_args()

    humans = [r for r in load_lenient(str(PRIVATE / "human_v2.jsonl")) if r["split"] == "train"]
    ais: list[dict] = []
    for path in PRIVATE.glob("ai_v2_*.jsonl"):
        ais.extend(r for r in load_lenient(str(path)) if r["split"] == "train")
    if not humans or not ais:
        raise SystemExit("missing v2 train data")

    rng = random.Random(SEED)
    humans_by_len = sorted(humans, key=lambda r: words(str(r["text"])))
    targets: list[float] = []
    while len(targets) < args.n:
        targets.extend(SPLICE_TARGETS)
    targets = targets[: args.n]
    rng.shuffle(targets)

    rows = []
    for index, target in enumerate(targets, start=1):
        donors = [ais[(index * 3) % len(ais)], ais[(index * 3 + 1) % len(ais)], ais[(index * 3 + 2) % len(ais)]]
        donor_words = sum(words(str(d["text"])) for d in donors)
        human = next(
            (h for h in humans_by_len if target * words(str(h["text"])) / max(1e-9, 1 - target) <= donor_words * 0.9),
            humans_by_len[0],
        )
        result = splice(
            str(human["text"]),
            [str(d["text"]) for d in donors],
            target,
            "sentence" if index % 2 else "paragraph",
            rng,
        )
        rows.append(
            {
                "id": f"hyb2-{index:03d}",
                "text": " ".join(result["sentence_units"]),
                "label": result["doc_label"],
                "subtype": "hybrid",
                "model": "+".join(sorted({d["model"] for d in donors})),
                "source": "v2-splice",
                "target_share": target,
                "sentence_labels": result["sentence_labels"],
                "true_ai_word_share": result["true_ai_word_share"],
                "split": "train",
            }
        )

    out = PRIVATE / "hybrids_v2.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    realized = [r["true_ai_word_share"] for r in rows]
    positives = sum(1 for r in rows if r["label"] == 1)
    print(f"wrote {len(rows)} hybrids -> {out}; mean share {sum(realized) / len(realized):.1f}%; doc_label=1 {positives}")


if __name__ == "__main__":
    main()
