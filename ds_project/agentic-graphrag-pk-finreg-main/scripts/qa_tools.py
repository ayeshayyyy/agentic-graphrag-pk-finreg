"""QA benchmark tooling (issues #37-#40). Authors never need the KG: everything here reads source text only.

    python scripts/qa_tools.py from-csv authored.csv data/qa/all.jsonl   # spreadsheet -> QAItem jsonl (validated)
    python scripts/qa_tools.py check data/qa/all.jsonl                    # quotes must occur in the source pages
    python scripts/qa_tools.py kappa review_a.csv review_b.csv            # Cohen's kappa between two reviewers
    python scripts/qa_tools.py split data/qa/all.jsonl                    # stratified 30/70 dev/test + test lock hash

CSV columns (one row per question; multiple evidence spans separated by " || "):
    qa_id, author, question, answer, key_facts (separated by ";"), doc_id, page, quote, type, hops, answerable
Reviewer CSV columns: qa_id, accept (1/0), type (reviewer's own label)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contracts.models import QAItem
from jsonl_io import read_csv, read_jsonl

TYPES = {"fee_lookup", "provision_lookup", "definition", "exception", "amendment", "temporal_comparison",
         "cross_document", "required_documents", "unanswerable_out_of_corpus", "unanswerable_not_stated"}


def from_csv(src: str, dst: str) -> None:
    rows = read_csv(src)
    out = []
    for r in rows:
        answerable = str(r.get("answerable", "1")).strip().lower() in {"1", "true", "yes", "y"}
        docs = [x.strip() for x in r.get("doc_id", "").split("||")]
        pages = [x.strip() for x in str(r.get("page", "")).split("||")]
        quotes = [x.strip() for x in r.get("quote", "").split("||")]
        spans = [{"doc_id": d, "page": int(p) if p.isdigit() else None, "quote": q}
                 for d, p, q in zip(docs, pages, quotes) if d and q]
        item = QAItem(qa_id=r["qa_id"].strip(), question=r["question"].strip(), answer=r["answer"].strip(),
                      key_facts=[k.strip() for k in r.get("key_facts", "").split(";") if k.strip()],
                      evidence_spans=spans, type=r["type"].strip(), hops=int(r.get("hops") or 1),
                      answerable=answerable, split="dev")  # split assigned later by `split`
        if item.type not in TYPES:
            raise ValueError(f"{item.qa_id}: unknown type {item.type!r}; use one of {sorted(TYPES)}")
        if answerable and (not item.key_facts or not item.evidence_spans):
            raise ValueError(f"{item.qa_id}: answerable items need key_facts and at least one evidence span")
        out.append(item)
    ids = [q.qa_id for q in out]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate qa_ids: {sorted(dup)}")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(q.model_dump_json() + "\n" for q in out)
    print(f"{len(out)} items -> {dst}")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("’", "'")).strip()


def check(path: str) -> None:
    pages = defaultdict(str)
    for r in read_jsonl(ROOT / "data/processed/pages.jsonl"):
        pages[(r["doc_id"], int(r["page"]))] = _norm(r["clean_text"] or "")
    bad = 0
    items = [QAItem.model_validate(x) for x in read_jsonl(path)]
    for q in items:
        for s in q.evidence_spans:
            quote = _norm(s.get("quote", ""))
            cands = [pages[(s["doc_id"], s["page"])]] if s.get("page") else [v for (d, _), v in pages.items()
                                                                               if d == s["doc_id"]]
            # quotes may cross a page break
            if s.get("page"):
                cands.append(pages[(s["doc_id"], s["page"])] + " " + pages[(s["doc_id"], s["page"] + 1)])
            if not any(quote in c for c in cands):
                words = quote.split()
                if not any(sum(w in c for w in words) / max(1, len(words)) >= 0.9 for c in cands):
                    bad += 1
                    print(f"NOT FOUND {q.qa_id} {s['doc_id']} p{s.get('page')}: {s.get('quote', '')[:80]}")
    print(f"{len(items)} items, {bad} evidence spans not found in the source text")


def kappa(a_csv: str, b_csv: str) -> None:
    A = {r["qa_id"]: r for r in read_csv(a_csv)}
    B = {r["qa_id"]: r for r in read_csv(b_csv)}
    ids = sorted(set(A) & set(B))

    def cohen(la, lb):
        n = len(la)
        po = sum(x == y for x, y in zip(la, lb)) / n
        cats = set(la) | set(lb)
        pe = sum((la.count(c) / n) * (lb.count(c) / n) for c in cats)
        return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0

    acc = cohen([A[i]["accept"].strip() for i in ids], [B[i]["accept"].strip() for i in ids])
    typ = cohen([A[i].get("type", "").strip() for i in ids], [B[i].get("type", "").strip() for i in ids])
    print(json.dumps({"items": len(ids), "kappa_accept": acc, "kappa_type": typ}, indent=2))


def split(path: str, dev_share: float = 0.3, seed: int = 20261116) -> None:
    items = [QAItem.model_validate(x) for x in read_jsonl(path)]
    strata = defaultdict(list)
    for q in items:
        strata[(q.type, min(q.hops, 3), q.answerable)].append(q)
    rng = random.Random(seed)
    dev, test = [], []
    for key in sorted(strata, key=str):
        group = sorted(strata[key], key=lambda q: q.qa_id)
        rng.shuffle(group)
        k = max(1, round(len(group) * dev_share)) if len(group) > 1 else (1 if rng.random() < dev_share else 0)
        dev += [q.model_copy(update={"split": "dev"}) for q in group[:k]]
        test += [q.model_copy(update={"split": "test"}) for q in group[k:]]
    qa_dir = ROOT / "data" / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dev", dev), ("test", test)):
        with open(qa_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(q.model_dump_json() + "\n" for q in sorted(rows, key=lambda q: q.qa_id))
    digest = hashlib.sha256((qa_dir / "test.jsonl").read_bytes()).hexdigest()
    (qa_dir / "test.sha256").write_text(digest + "\n")
    print(f"dev {len(dev)}, test {len(test)}; test locked with sha256 {digest[:16]}... (commit data/qa/test.sha256)")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"from-csv": from_csv, "check": check, "kappa": kappa, "split": split}[cmd](*rest)
