"""Record ZeroGPT verdicts into key.txt (appends/updates a 'zerogpt' column).

Usage: python scripts/zerogpt_verdict.py <item_number> "<verbatim verdict>"
Example: python scripts/zerogpt_verdict.py 1 "100%"
Keeps an untouched backup at key.orig.tsv if the file was never backed up.
"""

import sys
from pathlib import Path

PACK = Path(__file__).resolve().parents[1] / "data/calibration_v2/zerogpt_pack"
KEY = PACK / "key.txt"
ORIG = PACK / "key.orig.tsv"

item = sys.argv[1].zfill(2)
verdict = sys.argv[2].strip()

lines = KEY.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
header = lines[0].split("\t")
if "zerogpt" not in header:
    if not ORIG.exists():
        ORIG.write_bytes(KEY.read_bytes())
    header.append("zerogpt")
rows = []
found = False
for line in lines[1:]:
    if not line.strip():
        continue
    cols = line.split("\t")
    while len(cols) < len(header):
        cols.append("")
    if cols[0] == item:
        cols[header.index("zerogpt")] = verdict
        found = True
    rows.append("\t".join(cols))
if not found:
    raise SystemExit(f"item {item} not found in key.txt")
KEY.write_text("\n".join(["\t".join(header), *rows]) + "\n", encoding="utf-8")
print(f"item {item} -> zerogpt={verdict}")
