"""Build the 60 hybrid samples (Step 5) - resume AFTER Erica supplies edited.jsonl.

Composition:
  20 sentence-level splices  (human text with AI sentences spliced in)
  20 paragraph-level splices (human text with AI paragraphs spliced in)
   20 edited-derived hybrids (Eric's hand-edited AI posts; a sentence diff vs
      to_edit.jsonl gives provenance: unchanged sentences stay AI, new or
      changed sentences become human)

Splice targets cycle 25/50/75% AI words. Every row records the realized true
AI word share and per-sentence labels. Document label = 1 iff the true share
is >= 70% (the review policy). All texts stay under data/heldout/private/.
"""

from __future__ import annotations

import difflib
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


def words(text: str) -> int:
    return len(text.split())


def _load(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (PRIVATE / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def get_units(text: str, unit_type: str) -> list[str]:
    if unit_type == "sentence":
        return split_sentences(text)
    paragraphs = [para.strip() for para in re.split(r"\n\s*\n", text) if para.strip()]
    if len(paragraphs) >= 2:
        return paragraphs
    # Single-blob text: fall back to thirds of the sentence list.
    sentences = split_sentences(text)
    if len(sentences) < 3:
        return sentences
    size = max(1, len(sentences) // 3)
    return ["\n".join(sentences[i : i + size]) for i in range(0, len(sentences), size)]


def splice(human_text: str, ai_text: str, ai_share: float, unit_type: str, rng: random.Random) -> dict:
    """Splice AI units into the human text until the AI word share is met."""
    human_units = get_units(human_text, unit_type)
    ai_units = get_units(ai_text, unit_type)
    rng.shuffle(ai_units)

    human_word_count = sum(words(unit) for unit in human_units)
    needed = round(ai_share * human_word_count / max(1e-9, 1.0 - ai_share))
    chosen: list[str] = []
    used = 0
    for unit in ai_units:
        if used >= needed:
            break
        if used + words(unit) <= needed * 1.5 or not chosen:
            chosen.append(unit)
            used += words(unit)

    k = min(len(chosen), len(human_units) + 1)
    positions = sorted(rng.sample(range(len(human_units) + 1), k))
    insertions = dict(zip(positions, chosen))

    labeled: list[tuple[str, int]] = []
    for index, unit in enumerate(human_units):
        if index in insertions:
            labeled.append((insertions[index], 1))
        labeled.append((unit, 0))
    for position in positions[len(human_units):]:
        if position in insertions:
            labeled.append((insertions[position], 1))

    ai_word_count = sum(words(unit) for unit, label in labeled if label == 1)
    all_word_count = sum(words(unit) for unit, _ in labeled) or 1
    realized = ai_word_count / all_word_count
    return {
        "sentence_units": [unit for unit, _ in labeled],
        "sentence_labels": [label for _, label in labeled],
        "true_ai_word_share": round(realized * 100.0, 1),
        "doc_label": 1 if realized >= 0.70 else 0,
    }


def diff_edited(original: str, edited: str) -> dict:
    """Provenance by diff: unchanged sentence -> AI(1); new/changed -> human(0)."""
    orig_sentences = split_sentences(original)
    edit_sentences = split_sentences(edited)
    matcher = difflib.SequenceMatcher(None, [s.strip() for s in orig_sentences], [s.strip() for s in edit_sentences])
    ai_edited_positions: set[int] = set()
    for matching_block in matcher.get_matching_blocks():
        for offset in range(matching_block.size):
            ai_edited_positions.add(matching_block.b + offset)
    labeled = [
        (sentence, 1 if index in ai_edited_positions else 0)
        for index, sentence in enumerate(edit_sentences)
    ]
    ai_word_count = sum(words(unit) for unit, label in labeled if label == 1)
    all_word_count = sum(words(unit) for unit, _ in labeled) or 1
    realized = ai_word_count / all_word_count
    return {
        "sentence_units": [unit for unit, _ in labeled],
        "sentence_labels": [label for _, label in labeled],
        "true_ai_word_share": round(realized * 100.0, 1),
        "doc_label": 1 if realized >= 0.70 else 0,
    }


def main() -> None:
    if not (PRIVATE / "edited.jsonl").exists():
        raise SystemExit("Stop: data/heldout/private/edited.jsonl is missing - waiting for Erica's hand edits.")
    rng = random.Random(SEED)
    humans = _load("human_posts.jsonl")
    ai_remaining = _load("ai_posts_remaining.jsonl")
    to_edit = _load("to_edit.jsonl")
    edited = {row["id"]: row for row in _load("edited.jsonl")}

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
    for index, ai_share in enumerate(target_shares(20), start=1):
        human = humans[(index * 3) % len(humans)]
        ai = ai_remaining[(index * 5) % len(ai_remaining)]
        hybrids.append(
            {
                "id": f"hyb-sent-{index:02d}",
                "kind": "sentence-splice",
                "target_share": ai_share,
                "source_human_id": human["id"],
                "source_ai_id": ai["id"],
                **splice(str(human["text"]), str(ai["text"]), ai_share, "sentence", rng),
            }
        )
    for index, ai_share in enumerate(target_shares(20), start=1):
        human = humans[(index * 7 + 11) % len(humans)]
        ai = ai_remaining[(index * 13 + 5) % len(ai_remaining)]
        hybrids.append(
            {
                "id": f"hyb-para-{index:02d}",
                "kind": "paragraph-splice",
                "target_share": ai_share,
                "source_human_id": human["id"],
                "source_ai_id": ai["id"],
                **splice(str(human["text"]), str(ai["text"]), ai_share, "paragraph", rng),
            }
        )
    for index, original in enumerate(to_edit[:20], start=1):
        edited_row = edited.get(original["id"])
        if edited_row is None:
            raise SystemExit(f"edited.jsonl is missing id {original['id']}")
        hybrids.append(
            {
                "id": f"hyb-edit-{index:02d}",
                "kind": "edited-ai",
                "target_share": None,
                "source_ai_id": original["id"],
                **diff_edited(str(original["text"]), str(edited_row["text"])),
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
    assert_no_leakage([{"id": row["id"], "text": row["text"]} for row in hybrids], forbidden)

    (PRIVATE / "hybrids.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hybrids), encoding="utf-8"
    )
    shares = [row["true_ai_word_share"] for row in hybrids]
    positives = sum(1 for row in hybrids if row["doc_label"] == 1)
    print(
        f"wrote {len(hybrids)} hybrids; mean realized share {sum(shares) / len(shares):.1f}%; "
        f"doc_label=1 count {positives}"
    )


if __name__ == "__main__":
    main()
