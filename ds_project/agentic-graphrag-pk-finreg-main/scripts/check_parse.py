"""Parse accuracy checks for Stage 3 (issues #15, #16).

    python scripts/check_parse.py metrics      # every MetricTuple value must occur verbatim on its PDF page
    python scripts/check_parse.py sample       # 10 pages per family with the section labels assigned to them

`metrics` writes reports/metric_exactness.json (committed). `sample` prints to the console for the manual
label check; record the verdicts in reports/parse_accuracy.md.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jsonl_io import read_csv, read_jsonl


def norm(s: str) -> str:
    s = re.sub(r"\(cid:\d+\)", " ", s)
    return re.sub(r"\s+", "", s)


def check_metrics() -> None:
    import pdfplumber

    paths = {r["doc_id"]: ROOT / "data" / "raw" / r["path"] for r in read_csv(ROOT / "data/raw/manifest.csv")}
    metrics = read_jsonl(ROOT / "data/processed/metrics.jsonl")
    by_page = defaultdict(list)
    for m in metrics:
        by_page[(m["doc_id"], m["page"])].append(m)
    ok = Counter()
    total = Counter()
    misses = []
    for doc_id in sorted({d for d, _ in by_page}):
        with pdfplumber.open(paths[doc_id]) as pdf:
            for (d, page), ms in sorted(by_page.items()):
                if d != doc_id:
                    continue
                pg = pdf.pages[page - 1]
                text = norm(pg.extract_text() or "")
                cells = " ".join(norm(c or "") for t in pg.extract_tables() for row in t for c in row)
                for m in ms:
                    total[doc_id] += 1
                    v = norm(m["value"])
                    if v and (v in text or v in cells):
                        ok[doc_id] += 1
                    elif len(misses) < 30:
                        misses.append({"doc_id": d, "page": page, "value": m["value"][:120]})
    rep = {"metrics": sum(total.values()), "exact_on_page": sum(ok.values()),
           "exact_rate": round(sum(ok.values()) / max(1, sum(total.values())), 4),
           "by_doc": {d: {"n": total[d], "exact": ok[d], "rate": round(ok[d] / total[d], 4)} for d in sorted(total)},
           "sample_misses": misses}
    (ROOT / "reports" / "metric_exactness.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "by_doc"}, indent=2))


FAMILIES = {
    "ordinance": ["federal-1b611d31c667"],
    "rules": ["federal-6748584fa32d"],
    "finance_act": ["federal-a17a0c7d2082", "federal-49ad283594c4", "federal-6b12faf0b1e9"],
    "bank": ["hbl-614f617c3c2f", "hbl-7703e8b6bf8d", "meezan-49f6a83ddc2d"],
}


def sample() -> None:
    units = read_jsonl(ROOT / "data/processed/units.jsonl")
    pages = {(r["doc_id"], int(r["page"])): r for r in read_jsonl(ROOT / "data/processed/pages.jsonl")}
    rng = random.Random(7)
    for fam, docs in FAMILIES.items():
        cands = sorted({(u["doc_id"], p) for u in units if u["doc_id"] in docs for p in u["pages"]})
        for doc_id, page in rng.sample(cands, 10):
            print(f"\n===== {fam} {doc_id} p{page}")
            labels = list(dict.fromkeys(u["section"] for u in units if u["doc_id"] == doc_id and page in u["pages"]))
            for lab in labels[:8]:
                print("  LABEL:", lab[:150])
            text = pages.get((doc_id, page), {}).get("clean_text", "")
            heads = [ln for ln in text.splitlines() if re.match(r"^\W{0,3}(\d{1,3}[A-Z]{0,4}[.;:]|\(\d+[A-Z]?\)|CHAPTER|PART|[A-Z ]{8,}$)", ln.strip())]
            for h in heads[:8]:
                print("  TEXT :", h[:150])


if __name__ == "__main__":
    {"metrics": check_metrics, "sample": sample}[sys.argv[1]]()
