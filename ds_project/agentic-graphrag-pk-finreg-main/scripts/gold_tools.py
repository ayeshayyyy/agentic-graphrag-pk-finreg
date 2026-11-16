"""Gold extraction set (issue #22) as a spreadsheet, for annotators.

    python scripts/gold_tools.py to-csv      # data/kg/gold_template.jsonl -> data/kg/gold_annotation.csv
    python scripts/gold_tools.py from-csv    # filled data/kg/gold_annotation.csv -> data/kg/gold_extraction.jsonl

The CSV has one block of rows per chunk: the first row of each chunk carries its text; annotators add one row per
fact below it (same chunk_id), filling relation / object / evidence. Leave a chunk with no fact rows if it states
no facts. Both files contain document text: they are git-ignored, share them privately.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jsonl_io import read_csv, read_jsonl

KG = ROOT / "data" / "kg"
FIELDS = ["chunk_id", "section", "text", "relation", "object", "evidence", "annotator", "notes"]
RELATIONS = {"APPLIES_TO", "REQUIRES_DOC", "CONDITIONED_ON", "EXCEPTED_IF", "LIMIT_SET_TO"}


def to_csv() -> None:
    rows = read_jsonl(KG / "gold_template.jsonl")
    with open(KG / "gold_annotation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"chunk_id": r["chunk_id"], "section": r["section"], "text": r["text"]})
            for _ in range(3):  # empty fact rows to fill in; add more as needed
                w.writerow({"chunk_id": r["chunk_id"]})
    print(f"{len(rows)} chunks -> {KG / 'gold_annotation.csv'}")


def from_csv() -> None:
    template = {r["chunk_id"]: r for r in read_jsonl(KG / "gold_template.jsonl")}
    facts = defaultdict(list)
    problems = 0
    for i, r in enumerate(read_csv(KG / "gold_annotation.csv"), start=2):
        cid = (r.get("chunk_id") or "").strip()
        rel = (r.get("relation") or "").strip().upper()
        if not cid or not rel:
            continue
        if cid not in template:
            print(f"row {i}: unknown chunk_id {cid}")
            problems += 1
            continue
        if rel not in RELATIONS:
            print(f"row {i}: relation {rel!r} not one of {sorted(RELATIONS)}")
            problems += 1
            continue
        ev = (r.get("evidence") or "").strip()
        if ev and " ".join(ev.split()).lower() not in " ".join(template[cid]["text"].split()).lower():
            print(f"row {i}: evidence not found verbatim in the chunk text (check the copy): {ev[:60]}")
            problems += 1
        facts[cid].append({"relation": rel, "object": (r.get("object") or "").strip(), "evidence": ev})
    with open(KG / "gold_extraction.jsonl", "w", encoding="utf-8") as f:
        for cid, t in template.items():
            f.write(json.dumps({"chunk_id": cid, "doc_id": t["doc_id"], "section": t["section"],
                                "facts": facts.get(cid, [])}, ensure_ascii=False) + "\n")
    print(f"{sum(len(v) for v in facts.values())} facts over {len(template)} chunks -> gold_extraction.jsonl; "
          f"{problems} problems")


if __name__ == "__main__":
    {"to-csv": to_csv, "from-csv": from_csv}[sys.argv[1]]()
