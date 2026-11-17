"""Parse every document into structural units, chunks and metric tuples (issues #15-#17).

    python -m ingest.parse            # all documents
    python -m ingest.parse --doc hbl-614f617c3c2f

Outputs (git-ignored, they contain document text):
    data/processed/units.jsonl     structural units with heading paths and page spans
    data/processed/chunks.jsonl    parent + child Chunk records (contracts.models.Chunk)
    data/processed/metrics.jsonl   MetricTuple records from bank tables
Committed summary:
    reports/parse_report.json      coverage and size statistics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .bank_tables import parse_bank_pdf
from .chunk import CHILD_MAX, PARENT_MAX, build_chunks
from .sbp import parse_sbp_circular, parse_sbp_regulation
from .structure import Unit, parse_statute
from .tokens import count_tokens, tokenizer_name

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
TOC_RE = re.compile(r"\b(table of contents|contents|index)\b", re.IGNORECASE)
FOOTNOTED_TYPES = {"ordinance", "rules"}


def load_pages() -> dict[str, list[dict]]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    with open(PROC / "pages.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_doc[r["doc_id"]].append(r)
    for rows in by_doc.values():
        rows.sort(key=lambda r: int(r["page"]))
    return by_doc


def load_docs() -> dict[str, dict]:
    with open(PROC / "documents.csv", encoding="utf-8") as f:
        docs = {r["doc_id"]: r for r in csv.DictReader(f)}
    with open(ROOT / "data" / "raw" / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["doc_id"] in docs:
                docs[r["doc_id"]]["path"] = r["path"]
    return docs


def usable(r: dict) -> bool:
    return str(r.get("low_quality")) != "True" and bool((r.get("clean_text") or "").strip())


def is_toc(text: str) -> bool:
    head = text[:400]
    return bool(TOC_RE.search(head)) and len(re.findall(r"\b\d{1,2}\s*[-–]\s*\d{1,2}\b|\s\d{1,2}$", text, re.MULTILINE)) > 3


def parse_doc(doc: dict, pages: list[dict]):
    doc_id = doc["doc_id"]
    good = [r for r in pages if usable(r)]
    if doc["regulator"] == "BANK":
        skip = {int(r["page"]) for r in pages if not usable(r) or is_toc(r["clean_text"] or "")}
        pdf = ROOT / "data" / "raw" / doc["path"]
        units, metrics = parse_bank_pdf(str(pdf), doc_id, doc["publisher"], doc.get("version_date", ""), skip)
        return units, metrics, good
    if doc["regulator"] == "SBP":
        sbp_pages = [(int(r["page"]), r["clean_text"]) for r in good]
        if doc["doc_type"] == "circular":
            return parse_sbp_circular(doc_id, doc["title"], sbp_pages), [], good
        return parse_sbp_regulation(doc_id, sbp_pages), [], good
    units = parse_statute(
        doc_id, doc["title"], [(int(r["page"]), r["clean_text"]) for r in good],
        footnotes=doc["doc_type"] in FOOTNOTED_TYPES, monotonic=doc["doc_type"] == "amending-act",
    )
    return units, [], good


def coverage(units: list[Unit], good_pages: list[dict]) -> dict:
    tok_all = sum(count_tokens(u.text) for u in units)
    if units and units[0].family == "bank":
        sectioned = sum(count_tokens(u.text) for u in units if u.kind == "bank_row" or len(u.path) > 0
                        and u.path != ["Schedule of charges"])
        structured = sectioned
    else:
        sectioned = sum(count_tokens(u.text) for u in units
                        if any(p.startswith(("s.", "Regulation ")) for p in u.path))
        structured = sum(count_tokens(u.text) for u in units if u.path != ["Preamble"])
    page_tok = sum(int(r["tokens"]) for r in good_pages)
    return {
        "unit_tokens": tok_all,
        "page_tokens_cl100k": page_tok,
        "share_in_section": round(sectioned / tok_all, 3) if tok_all else 0.0,
        "share_structured": round(structured / tok_all, 3) if tok_all else 0.0,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", action="append", help="only these doc_ids (repeatable)")
    args = ap.parse_args(argv)
    docs = load_docs()
    pages = load_pages()
    ids = args.doc or list(docs)
    titles = {d: docs[d]["title"] for d in docs}
    all_units, all_chunks, all_metrics, report = [], [], [], {"tokenizer": tokenizer_name(), "docs": {}}
    for doc_id in ids:
        units, metrics, good = parse_doc(docs[doc_id], pages.get(doc_id, []))
        chunks, u2c = build_chunks(units, titles)
        for m in metrics:
            m.chunk_id = u2c.get(m.chunk_id, m.chunk_id)
        for u in units:
            u.meta["chunk_id"] = u2c.get(u.unit_id)
        kinds = defaultdict(int)
        for u in units:
            kinds[u.kind] += 1
        children = [c for c in chunks if c.parent_id]
        parents = [c for c in chunks if not c.parent_id]
        cov = coverage(units, good)
        report["docs"][doc_id] = {
            "regulator": docs[doc_id]["regulator"],
            "units": len(units),
            "unit_kinds": dict(kinds),
            "sections": len({tuple(u.path[:-1] if u.kind == "subsection" else u.path) for u in units}),
            "parents": len(parents),
            "children": len(children),
            "metrics": len(metrics),
            "child_tokens_max": max((c.token_count for c in children), default=0),
            "parent_tokens_max": max((c.token_count for c in parents), default=0),
            "parent_tokens_median": statistics.median([c.token_count for c in parents]) if parents else 0,
            **cov,
        }
        print(doc_id, json.dumps(report["docs"][doc_id]))
        all_units += units
        all_chunks += chunks
        all_metrics += metrics
    over = [c.chunk_id for c in all_chunks if c.parent_id and c.token_count > CHILD_MAX]
    report["totals"] = {
        "units": len(all_units),
        "parents": sum(1 for c in all_chunks if not c.parent_id),
        "children": sum(1 for c in all_chunks if c.parent_id),
        "metrics": len(all_metrics),
        "children_over_limit": len(over),
        "child_max": CHILD_MAX,
        "parent_max": PARENT_MAX,
    }
    suffix = "" if not args.doc else ".partial"
    with open(PROC / f"units.jsonl{suffix}", "w", encoding="utf-8") as f:
        for u in all_units:
            f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")
    with open(PROC / f"chunks.jsonl{suffix}", "w", encoding="utf-8") as f:
        f.writelines(c.model_dump_json() + "\n" for c in all_chunks)
    with open(PROC / f"metrics.jsonl{suffix}", "w", encoding="utf-8") as f:
        for m in all_metrics:
            f.write(m.model_dump_json() + "\n")
    if not args.doc:
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports" / "parse_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
