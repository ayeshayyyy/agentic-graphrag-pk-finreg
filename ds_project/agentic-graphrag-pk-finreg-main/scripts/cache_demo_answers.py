"""Build the demo's cached answers from evaluation runs (issue #49, cached mode).

    python scripts/cache_demo_answers.py data/runs/A4_seed_hf-...  [more run dirs]

Writes data/demo/cached_answers.jsonl (question, answer). Later runs win for the same question.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jsonl_io import read_jsonl


def main(run_dirs: list[str]) -> None:
    out = {}
    for d in run_dirs:
        for r in read_jsonl(Path(d) / "answers.jsonl"):
            if r["answer"]["text"]:
                out[r["question"]] = {"question": r["question"], "system": r["system"], "answer": r["answer"]}
    dst = ROOT / "data" / "demo" / "cached_answers.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(v, ensure_ascii=False) + "\n" for v in out.values())
    print(f"{len(out)} cached answers -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1:])
