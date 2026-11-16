"""LLM fact extraction with constrained JSON (issues #24, #25). Runs on the GPU (gpu/01_kg_extraction.ipynb).

The subject of every fact is implicit: the provision / product the chunk belongs to. The model only
lists objects per relation, which is a much easier task for a 1.5-3B model than free triples:

    APPLIES_TO -> Entity, REQUIRES_DOC -> RequiredDocument, CONDITIONED_ON / EXCEPTED_IF -> Condition,
    LIMIT_SET_TO -> Metric (a rate, amount, threshold or time limit, copied verbatim)

Each fact must quote ``evidence`` that occurs in the chunk; facts whose evidence can't be found are
dropped (provenance rule, docs/ontology.md).

    python -m kg.llm_extract --llm hf:Qwen/Qwen2.5-3B-Instruct --out data/kg/llm_extractions.jsonl
    python -m kg.llm_extract --llm hf:... --gold data/kg/gold_extraction.jsonl --shots 3   # bake-off (#25)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from contracts.models import Chunk
from jsonl_io import iter_lines, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"

FactRelation = Literal["APPLIES_TO", "REQUIRES_DOC", "CONDITIONED_ON", "EXCEPTED_IF", "LIMIT_SET_TO"]
OBJECT_TYPE = {
    "APPLIES_TO": "Entity",
    "REQUIRES_DOC": "RequiredDocument",
    "CONDITIONED_ON": "Condition",
    "EXCEPTED_IF": "Condition",
    "LIMIT_SET_TO": "Metric",
}


class Fact(BaseModel):
    relation: FactRelation
    object: str = Field(max_length=160, description="short canonical phrase, e.g. 'non-resident person', 'CNIC', '20%'")
    evidence: str = Field(max_length=300, description="exact quote from the text that states this fact")


class Extraction(BaseModel):
    facts: list[Fact] = Field(default_factory=list, max_length=10)


SYSTEM = """You extract facts from Pakistani tax law and bank schedules of charges for a knowledge graph.
The text is one provision. List the facts it states, each as one of:
- APPLIES_TO: a person or class the provision binds (e.g. "non-resident person", "banking company", "employer").
- REQUIRES_DOC: a document someone must provide (e.g. "CNIC", "NICOP", "certificate of deduction").
- CONDITIONED_ON: a condition under which it applies (e.g. "tax year 2025 and onwards").
- EXCEPTED_IF: an exception or exemption (e.g. "income exempt under the Second Schedule").
- LIMIT_SET_TO: a rate, amount, threshold, fee or time limit, copied exactly (e.g. "15%", "Rs. 1,400/- Flat", "within 30 days").
"evidence" must be copied word for word from the text. Use at most 10 facts. If none, return {"facts": []}."""

FEW_SHOT = [
    (
        ("Income Tax Ordinance | chapter:X > s.149 Salary > (1)\n(1) Every employer paying salary to an employee "
        "shall, at the time of payment, deduct tax from the amount paid at the employee's average rate of tax."),
        Extraction(facts=[
            Fact(relation="APPLIES_TO", object="employer", evidence="Every employer paying salary to an employee"),
            Fact(relation="LIMIT_SET_TO", object="employee's average rate of tax",
                 evidence="at the employee's average rate of tax"),
            Fact(relation="CONDITIONED_ON", object="at the time of payment of salary",
                 evidence="at the time of payment"),
        ]),
    ),
    (
        ("HBL SOBC | DOMESTIC BANKING > Part L: MISCELLANEOUS CHARGES > 2 Cheque Book\nIssuance of cheque book "
        "(25 leaves)\nCharges: Rs. 300/- per cheque book\nFree for Senior Citizens holding valid CNIC"),
        Extraction(facts=[
            Fact(relation="LIMIT_SET_TO", object="Rs. 300/- per cheque book", evidence="Rs. 300/- per cheque book"),
            Fact(relation="EXCEPTED_IF", object="senior citizen", evidence="Free for Senior Citizens"),
            Fact(relation="REQUIRES_DOC", object="CNIC", evidence="holding valid CNIC"),
        ]),
    ),
    (
        ("Finance Act 2025 | s.10 Amendments in the Income Tax Ordinance > (5)\n(5) in section 7B, for the words "
        "\"fifteen per cent\" the words \"twenty per cent\" shall be substituted, with effect from the first day of "
        "July, 2025."),
        Extraction(facts=[
            Fact(relation="LIMIT_SET_TO", object="twenty per cent", evidence="the words \"twenty per cent\""),
            Fact(relation="CONDITIONED_ON", object="with effect from 1 July 2025",
                 evidence="with effect from the first day of July, 2025"),
        ]),
    ),
]


def build_user(chunk_text: str, shots: int) -> str:
    parts = []
    for text, ex in FEW_SHOT[:shots]:
        parts.append(f"Text:\n{text}\nJSON:\n{ex.model_dump_json()}")
    parts.append(f"Text:\n{chunk_text}\nJSON:")
    return "\n\n".join(parts)


def text_sha(text: str) -> str:
    """Stable id of a chunk's content, so extractions survive chunk-id renumbering after a re-parse."""
    import hashlib

    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()[:16]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()


def evidence_ok(evidence: str, text: str) -> bool:
    e, t = _norm(evidence), _norm(text)
    if len(e) < 3:
        return False
    if e in t:
        return True
    # tolerate the small model trimming punctuation: require 90% of evidence tokens in order-insensitive bag
    toks = re.findall(r"[a-z0-9%]+", e)
    tt = set(re.findall(r"[a-z0-9%]+", t))
    return len(toks) >= 3 and sum(x in tt for x in toks) / len(toks) >= 0.9


def select_chunks(chunks: list[Chunk], include_bank_rows: bool = False) -> list[Chunk]:
    """Child chunks worth extracting: statute text and bank notes (bank rows are already tables)."""
    out = []
    for c in chunks:
        if not c.parent_id:
            continue
        if c.section.endswith("footnotes"):
            continue
        is_bank = c.doc_id.startswith(("hbl-", "meezan-"))
        if is_bank and not include_bank_rows and not re.search(r"\b(note|eligib|requir|document|condition)", c.text, re.IGNORECASE):
            continue
        if len(re.findall(r"[A-Za-z]{3,}", c.text)) < 15:
            continue
        out.append(c)
    return out


def extract_one(llm, chunk: Chunk, shots: int = 3, ex: Extraction | None = None, t: float | None = None) -> dict:
    t = t or time.time()
    if ex is None:
        ex = llm.generate_json(SYSTEM, build_user(chunk.text, shots), Extraction, max_new_tokens=600)
    facts = []
    dropped = 0
    for f in (ex.facts if ex else []):
        if evidence_ok(f.evidence, chunk.text):
            facts.append(f.model_dump())
        else:
            dropped += 1
    return {"chunk_id": chunk.chunk_id, "text_sha": text_sha(chunk.text), "doc_id": chunk.doc_id,
            "section": chunk.section, "page": chunk.pages[0],
            "facts": facts, "dropped_no_evidence": dropped, "json_ok": ex is not None,
            "model": llm.name, "shots": shots, "seconds": round(time.time() - t, 2)}


JSON_SYSTEM = SYSTEM + '\nReply with one JSON object only: {"facts": [{"relation": ..., "object": ..., "evidence": ...}]}'


def run(llm, chunks: list[Chunk], out: Path, shots: int = 3, limit: int | None = None,
        batch: int = 8) -> None:
    """Resumable: chunk ids already in ``out`` are skipped. Batched when the backend supports it;
    items whose batched output isn't valid JSON are redone one by one with constrained decoding."""
    from llm.backends import parse_model

    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["chunk_id"] for line in f if line.strip()}
    todo = [c for c in chunks if c.chunk_id not in done][: limit or None]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    can_batch = hasattr(llm, "generate_batch") and batch > 1
    step = batch if can_batch else 1
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), step):
            group = todo[i : i + step]
            if can_batch:
                t = time.time()
                outs = llm.generate_batch([(JSON_SYSTEM, build_user(c.text, shots)) for c in group], 600)
                recs = []
                for c, o in zip(group, outs):
                    ex = parse_model(o, Extraction)
                    recs.append(extract_one(llm, c, shots, ex=ex, t=t) if ex is not None
                                else extract_one(llm, c, shots))
            else:
                recs = [extract_one(llm, c, shots) for c in group]
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
            f.flush()
            n = i + len(group)
            if n % (step * 5) < step or n == len(todo):
                rate = (time.time() - t0) / n
                print(f"{n}/{len(todo)}  {rate:.1f}s/chunk  eta {rate * (len(todo) - n) / 60:.0f} min", flush=True)


def priority(c: Chunk) -> tuple:
    """Finance Acts, then bank schedules, then the Ordinance, then the Rules."""
    order = 3
    if c.doc_id.startswith(("hbl-", "meezan-")):
        order = 1
    elif "Finance Act" in c.text[:80]:
        order = 0
    elif "Ordinance" in c.text[:80]:
        order = 2
    return (order, c.doc_id, c.chunk_id)


def score_against_gold(pred_path: Path, gold_path: Path) -> dict:
    """Bake-off metric (#25): fact-level precision/recall, matching on (relation, normalised object overlap)."""
    def key_set(facts):
        return {(f["relation"], _norm(f["object"])) for f in facts}

    def match(p, g):
        return p[0] == g[0] and (p[1] in g[1] or g[1] in p[1])

    gold = {r["chunk_id"]: r["facts"] for r in read_jsonl(gold_path)}
    pred = {}
    for r in read_jsonl(pred_path):
        if r["chunk_id"] in gold:
            pred[r["chunk_id"]] = r["facts"]
    tp = fp = fn = 0
    for cid, gf in gold.items():
        g = key_set(gf)
        p = key_set(pred.get(cid, []))
        matched_g = {x for x in g if any(match(y, x) for y in p)}
        matched_p = {y for y in p if any(match(y, x) for x in g)}
        tp += len(matched_g)
        fn += len(g - matched_g)
        fp += len(p - matched_p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"chunks": len(gold), "covered": len(pred), "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0}


def main(argv: list[str] | None = None) -> None:
    from llm import get_llm

    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="hf:Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--chunks", type=Path, default=CHUNKS)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "kg" / "llm_extractions.jsonl")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gold", type=Path, help="only extract the gold chunks and print the score")
    ap.add_argument("--sample", type=Path, help="only extract the chunk ids listed in this jsonl")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)
    chunks = [Chunk.model_validate_json(line) for line in iter_lines(args.chunks)]
    if args.gold:
        ids = {r["chunk_id"] for r in read_jsonl(args.gold)}
        sel = [c for c in chunks if c.chunk_id in ids]
    elif args.sample:
        ids = [r["chunk_id"] for r in read_jsonl(args.sample)]
        by = {c.chunk_id: c for c in chunks}
        sel = [by[i] for i in ids if i in by]
    else:
        skip = set()
        kg_path = ROOT / "data" / "kg" / "kg.json"
        if kg_path.exists():
            kg = json.loads(kg_path.read_text(encoding="utf-8"))
            skip = {n["properties"]["doc_id"] for n in kg["nodes"]
                    if n["type"] == "Regulation" and n["properties"].get("status") == "superseded"}
        sel = sorted((c for c in select_chunks(chunks) if c.doc_id not in skip), key=priority)
    print(f"{len(sel)} chunks selected")
    llm = get_llm(args.llm)
    run(llm, sel, args.out, shots=args.shots, limit=args.limit, batch=args.batch)
    print("llm stats", llm.stats)
    if args.gold:
        print(json.dumps(score_against_gold(args.out, args.gold), indent=2))


if __name__ == "__main__":
    main()
