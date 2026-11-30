"""Build the hybrid samples (Step 5).

Composition: 30 sentence-level splices + 30 paragraph-level splices
(targets 25/50/75% AI share, cycled). Splices draw AI material from THREE
donor posts per hybrid so high AI-share targets are feasible; humans are
picked shortest-first for high targets so the requested share is attainable.

Deviation from the original spec (recorded here and in FROZEN.json): the
20 edit-derived hybrids are impossible because Erica's hand edits in
to_edit.jsonl were made IN PLACE, so the pre-edit AI originals were
overwritten - per-sentence provenance via diff is unrecoverable. Instead the
edited texts are kept as the "ai_edited" slice (document-level label 1, no
sentence labels) in the evaluation, and the 20 missing hybrids were replaced
with extra splices (30 sentence + 30 paragraph).

Every row records the realized true AI word share and per-sentence labels.
Document label = 1 iff the realized share is >= 70%. All texts stay under
data/heldout/private/.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_sniper.domain.layer4.windows import split_sentences
from ai_sniper.evaluation.leakage import assert_no_leakage, build_forbidden_index

PRIVATE = ROOT / "data/heldout/private"
SEED = 524287
SPLICE_TARGETS = (0.25, 0.50, 0.75)
N_SENTENCE = 30
N_PARAGRAPH = 30
DONORS_PER_SAMPLE = 3


def words(text: str) -> int:
    return len(text.split())


def load_lenient(name: str) -> list[dict]:
    """Parse JSONL, skipping non-JSON lines (e.g. stray human notes)."""
    rows: list[dict] = []
    skipped = 0
    for line in (PRIVATE / name).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("{"):
            skipped += 1
            continue
        rows.append(json.loads(stripped))
    if skipped:
        print(f"note: skipped {skipped} non-JSON line(s) in {name}")
    return rows


def get_units(text: str, unit_type: str) -> list[str]:
    if unit_type == "sentence":
        return [sentence.text for sentence in split_sentences(text)]
    paragraphs = [para.strip() for para in re.split(r"\n\s*\n", text) if para.strip()]
    if len(paragraphs) >= 2:
        return paragraphs
    # Single-blob text: fall back to thirds of the sentence list.
    sentence_texts = [sentence.text for sentence in split_sentences(text)]
    if len(sentence_texts) < 3:
        return sentence_texts
    size = max(1, len(sentence_texts) // 3)
    return ["\n".join(sentence_texts[i : i + size]) for i in range(0, len(sentence_texts), size)]


def splice(
    human_text: str,
    donor_texts: list[str],
    ai_share: float,
    unit_type: str,
    rng: random.Random,
) -> dict:
    """Splice AI units from donor posts into the human text until the share is met."""
    human_units = get_units(human_text, unit_type)
    ai_units: list[str] = []
    for donor in donor_texts:
        ai_units.extend(get_units(donor, unit_type))
    rng.shuffle(ai_units)

    total_donor_words = sum(words(text) for text in donor_texts)
    human_word_count = sum(words(unit) for unit in human_units)
    needed = round(ai_share * human_word_count / max(1e-9, 1.0 - ai_share))
    needed = min(needed, total_donor_words)  # feasibility cap

    chosen: list[str] = []
    used = 0
    for unit in ai_units:
        if used >= needed:
            break
        if used + words(unit) <= needed * 1.5 or not chosen:
            chosen.append(unit)
            used += words(unit)

    # Distribute all chosen AI units over up to len(human_units)+1 slots; a slot
    # may hold multiple consecutive AI units (an earlier version capped each slot
    # at one unit, which structurally capped realized AI share on short posts).
    k = min(len(chosen), len(human_units) + 1)
    positions = sorted(rng.sample(range(len(human_units) + 1), k))
    base, extra = divmod(len(chosen), k)
    insertions: dict[int, list[str]] = {p: [] for p in positions}
    chosen_iter = iter(chosen)
    for order, position in enumerate(positions):
        count = base + (1 if order < extra else 0)
        for _ in range(count):
            insertions[position].append(next(chosen_iter))

    labeled: list[tuple[str, int]] = []
    for index, unit in enumerate(human_units):
        if index in insertions:
            labeled.extend((ai_unit, 1) for ai_unit in insertions[index])
        labeled.append((unit, 0))
    if len(human_units) in insertions:
        labeled.extend((ai_unit, 1) for ai_unit in insertions[len(human_units)])

    ai_word_count = sum(words(unit) for unit, label in labeled if label == 1)
    all_word_count = sum(words(unit) for unit, _ in labeled) or 1
    realized = ai_word_count / all_word_count
    return {
        "sentence_units": [unit for unit, _ in labeled],
        "sentence_labels": [label for _, label in labeled],
        "true_ai_word_share": round(realized * 100.0, 1),
        "doc_label": 1 if realized >= 0.70 else 0,
    }


def feasible_with_donors(human_words: int, donor_words: int, target: float) -> float | None:
    """Max AI share achievable with the donor pool, or None if target is fine as-is."""
    if target == 0:
        return None
    needed = target * human_words / (1 - target)
    if needed <= donor_words * 0.9:
        return None  # target fine
    return donor_words * 0.9 / (human_words + donor_words * 0.9)


def main() -> None:
    rng = random.Random(SEED)
    humans = load_lenient("human_posts.jsonl")
    ai_remaining = load_lenient("ai_posts_remaining.jsonl")
    humans_by_len = sorted(humans, key=lambda row: words(str(row["text"])))

    def target_shares(count: int) -> list[float]:
        per_ratio = count // len(SPLICE_TARGETS)
        shares: list[float] = []
        for share in SPLICE_TARGETS:
            shares.extend([share] * per_ratio)
        while len(shares) < count:
            shares.append(SPLICE_TARGETS[len(shares) % len(SPLICE_TARGETS)])
        rng.shuffle(shares)
        return shares

    hybrids: list[dict] = []
    for index, ai_share in enumerate(target_shares(N_SENTENCE), start=1):
        donors = [ai_remaining[(index * 3) % len(ai_remaining)],
                  ai_remaining[(index * 3 + 1) % len(ai_remaining)],
                  ai_remaining[(index * 3 + 2) % len(ai_remaining)]]
        donor_words = sum(words(str(d["text"])) for d in donors)
        # shortest human that keeps the target feasible
        human = next(
            (h for h in humans_by_len if ai_share * words(str(h["text"])) / max(1e-9, 1 - ai_share) <= donor_words * 0.9),
            humans_by_len[0],
        )
        hybrids.append(
            {
                "id": f"hyb-sent-{index:02d}",
                "kind": "sentence-splice",
                "target_share": ai_share,
                "source_human_id": human["id"],
                "source_ai_ids": [d["id"] for d in donors],
                **splice(str(human["text"]), [str(d["text"]) for d in donors], ai_share, "sentence", rng),
            }
        )
    for index, ai_share in enumerate(target_shares(N_PARAGRAPH), start=1):
        donors = [ai_remaining[(index * 5 + 1) % len(ai_remaining)],
                  ai_remaining[(index * 5 + 2) % len(ai_remaining)],
                  ai_remaining[(index * 5 + 4) % len(ai_remaining)]]
        donor_words = sum(words(str(d["text"])) for d in donors)
        human = next(
            (h for h in humans_by_len if ai_share * words(str(h["text"])) / max(1e-9, 1 - ai_share) <= donor_words * 0.9),
            humans_by_len[0],
        )
        hybrids.append(
            {
                "id": f"hyb-para-{index:02d}",
                "kind": "paragraph-splice",
                "target_share": ai_share,
                "source_human_id": human["id"],
                "source_ai_ids": [d["id"] for d in donors],
                **splice(str(human["text"]), [str(d["text"]) for d in donors], ai_share, "paragraph", rng),
            }
        )

    forbidden = build_forbidden_index(
        [ROOT / p for p in (
            "data/calibration.jsonl",
            "data/calibration_layer4.jsonl",
            "data/corpus/human_pre2018.jsonl",
            "data/corpus/ai_generated.jsonl",
            "data/heldout/heldout_layer4.jsonl",
            "data/comparison/comparison_samples.json",
            "data/comparison/hybrid_samples.json",
        )]
    )
    assert_no_leakage([{"id": row["id"], "text": "\n".join(row["sentence_units"])} for row in hybrids], forbidden)

    (PRIVATE / "hybrids.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hybrids), encoding="utf-8"
    )
    shares = [row["true_ai_word_share"] for row in hybrids]
    positives = sum(1 for row in hybrids if row["doc_label"] == 1)
    by_target: dict[float, list[float]] = {}
    for row in hybrids:
        by_target.setdefault(row["target_share"], []).append(row["true_ai_word_share"])
    for target, values in sorted(by_target.items()):
        mean = sum(values) / len(values)
        print(f"target {target:.2f}: n={len(values)}, mean realized {mean:.1f}%")
    print(
        f"wrote {len(hybrids)} hybrids; mean realized share {sum(shares) / len(shares):.1f}%; "
        f"doc_label=1 count {positives}"
    )


if __name__ == "__main__":
    main()
