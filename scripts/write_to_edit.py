"""Write the 25 AI posts Erica will hand-edit (Step 4) and STOP.

Selects 25 posts from data/heldout/private/ai_posts.jsonl, excludes them from
the "ai" evaluation slice (recorded in ai_edit_selection.json), and writes
data/heldout/private/to_edit.jsonl. Erica edits them (reword some sentences,
add a personal detail, fix tone) and saves data/heldout/private/edited.jsonl
with the SAME ids. The hybrids + frozen evaluation resume once that file exists.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/heldout/private"

COUNT = 25
SEED = 135711


def main() -> None:
    edit_target = PRIVATE / "to_edit.jsonl"
    if edit_target.exists():
        # The edit targets were already written (early generation run) - only do bookkeeping.
        rows = [json.loads(line) for line in edit_target.read_text(encoding="utf-8").splitlines() if line.strip()]
        picked_ids = {row["id"] for row in rows}
        (PRIVATE / "ai_edit_selection.json").write_text(
            json.dumps({"selected_ids": sorted(picked_ids), "note": "early allocation via scripts/generate_to_edit.py"}, indent=2) + "\n",
            encoding="utf-8",
        )
        all_ai = [json.loads(line) for line in (PRIVATE / "ai_posts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        remaining = [row for row in all_ai if row["id"] not in picked_ids]
        (PRIVATE / "ai_posts_remaining.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in remaining), encoding="utf-8"
        )
        print(f"existing to_edit.jsonl respected ({len(rows)} targets); ai slice {len(remaining)} posts -> ai_posts_remaining.jsonl")
        return

    rows = [
        json.loads(line)
        for line in (PRIVATE / "ai_posts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    edit_marker = PRIVATE / "edited.jsonl"
    if edit_marker.exists():
        print("edited.jsonl already exists - Step 4 already delivered.")
        return

    rng = random.Random(SEED)
    picks = rng.sample(rows, COUNT)

    (PRIVATE / "to_edit.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picks), encoding="utf-8"
    )
    picked_ids = {row["id"] for row in picks}
    remaining = [row for row in rows if row["id"] not in picked_ids]
    (PRIVATE / "ai_posts_remaining.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in remaining), encoding="utf-8"
    )
    (PRIVATE / "ai_edit_selection.json").write_text(
        json.dumps({"selected_ids": sorted(picked_ids)}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"selected {len(picks)} AI posts for hand-editing -> {PRIVATE / 'to_edit.jsonl'}")
    print("ai evaluation slice now: data/heldout/private/ai_posts_remaining.jsonl")
    print(
        "STOP: hand-edit the 25 posts (reword some sentences, add a personal "
        "detail, fix tone) and save data/heldout/private/edited.jsonl with the "
        "same ids - then the hybrids + frozen evaluation resume."
    )


if __name__ == "__main__":
    main()
