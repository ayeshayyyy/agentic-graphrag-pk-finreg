"""Draw the 30-chunk gold extraction sample (issue #22) and write an annotation template.

    python scripts/make_gold_sample.py

Writes
    data/kg/gold_sample_ids.txt        committed: which chunks, so everyone annotates the same ones
    data/kg/gold_template.jsonl        private (has text): fill in "facts" and save as gold_extraction.jsonl

Stratified: 8 Ordinance, 5 Rules, 9 Finance Acts (3 each), 8 bank chunks. Same sample is used by the
GPU bake-off (#25), so the bake-off can be scored once annotation is done.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contracts.models import Chunk
from jsonl_io import iter_lines
from kg.llm_extract import select_chunks

QUOTA = {
    "federal-1b611d31c667": 8,  # Income Tax Ordinance
    "federal-6748584fa32d": 5,  # Income Tax Rules
    "federal-a17a0c7d2082": 3,  # Finance Act 2025
    "federal-49ad283594c4": 3,  # Finance Act 2026
    "federal-6b12faf0b1e9": 3,  # Finance Act 2024
    "hbl-614f617c3c2f": 3,      # HBL SOBC 2026-H2
    "hbl-7703e8b6bf8d": 3,      # HBL ISOBC 2026-H2
    "meezan-49f6a83ddc2d": 2,   # Meezan 2026-H1
}


def main() -> None:
    chunks = [Chunk.model_validate_json(line) for line in iter_lines(ROOT / "data/processed/chunks.jsonl")]
    pool = select_chunks(chunks)
    rng = random.Random(20261116)
    picked: list[Chunk] = []
    for doc, n in QUOTA.items():
        cands = [c for c in pool if c.doc_id == doc and c.token_count >= 80]
        picked += rng.sample(cands, min(n, len(cands)))
    out = ROOT / "data" / "kg"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gold_sample_ids.txt").write_text("\n".join(c.chunk_id for c in picked) + "\n", encoding="utf-8")
    with open(out / "gold_template.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section,
                                "page": c.pages[0], "text": c.text, "facts": []}, ensure_ascii=False) + "\n" for c in picked)
    print(f"{len(picked)} chunks -> {out / 'gold_template.jsonl'}")


if __name__ == "__main__":
    main()
