"""Automatic metrics (issue #42). Resolves #64 (evidence recall for every system, computed the same
way) and #65 (key-fact scoring instead of exact match).

* key_fact_recall: share of an item's key facts present in the answer. Numeric facts must match
  as numbers (Rs. 1,400/- == 1400); text facts need >= 80% of their content words in the answer.
* kf_all: every key fact present (strict correctness).
* evidence_recall: share of gold evidence spans whose quote (or doc+page) is in the context sent
  to the generator. Identical for graph and baselines because all go through the same Context.
* citation_valid: the answer passed the citation validator (no out-of-context ids, no unsupported numbers).
* citation_support: share of cited blocks that contain a key fact or a gold evidence quote.
* abstention: unanswerable items should abstain; answerable ones should not.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict

from agents.answer import numbers_in

WORD = re.compile(r"[a-z0-9%]+")
STOP = {"the", "of", "a", "an", "to", "in", "and", "or", "for", "is", "are", "per", "on", "by", "with", "be"}


def _words(s: str) -> list[str]:
    return [w for w in WORD.findall(s.lower()) if w not in STOP]


def fact_present(fact: str, answer: str) -> bool:
    nums = numbers_in(fact)
    a_nums = numbers_in(answer)
    if nums and not nums <= a_nums:
        return False
    words = [w for w in _words(fact) if not re.fullmatch(r"[\d,.%]+", w)]
    if not words:
        return bool(nums)
    aw = set(_words(answer))
    return sum(w in aw for w in words) / len(words) >= 0.8


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def span_in_context(span: dict, blocks: list[dict]) -> bool:
    quote = _norm(span.get("quote", ""))
    if quote:
        if any(quote in _norm(b["text"]) for b in blocks):
            return True
        # tolerate small OCR/whitespace differences: 85% of quote words in one block
        qw = _words(quote)
        if qw:
            for b in blocks:
                bw = set(_words(b["text"]))
                if sum(w in bw for w in qw) / len(qw) >= 0.85:
                    return True
        return False
    return any(b.get("doc_id") == span.get("doc_id") and span.get("page") in b.get("pages", []) for b in blocks)


def score_item(qa: dict, rec: dict) -> dict:
    ans = rec["answer"]["text"]
    abst = rec["answer"]["abstained"]
    blocks = rec["context"]
    out = {"qa_id": qa["qa_id"], "type": qa["type"], "hops": qa["hops"], "answerable": qa["answerable"],
           "abstained": abst, "latency_ms": rec["answer"]["latency_ms"]}
    if qa["answerable"]:
        facts = qa["key_facts"]
        present = [fact_present(f, ans) for f in facts] if not abst else [False] * len(facts)
        out["key_fact_recall"] = sum(present) / len(facts) if facts else 0.0
        out["kf_all"] = float(all(present)) if facts else 0.0
        spans = qa["evidence_spans"]
        out["evidence_recall"] = sum(span_in_context(s, blocks) for s in spans) / len(spans) if spans else None
        cited = rec["answer"]["citations"]
        if cited and not abst:
            by_id = {b["id"]: b for b in blocks}
            sup = 0
            for c in cited:
                t = by_id.get(c, {}).get("text", "")
                if any(fact_present(f, t) for f in facts) or any(span_in_context(s, [by_id.get(c, {"text": ""})])
                                                                for s in spans if s.get("quote")):
                    sup += 1
            out["citation_support"] = sup / len(cited)
    errors = [t for t in rec["answer"]["trace"] if t.get("step") == "validate" and t.get("unresolved")]
    out["citation_valid"] = float(not errors)
    # citations attached by code (agents.answer.attribute) rather than written by the model
    out["auto_cited"] = float(any(t.get("step") == "attribute" and not t.get("errors")
                                  for t in rec["answer"]["trace"]))
    return out


def aggregate(rows: list[dict]) -> dict:
    def mean(key, sel=lambda r: True):
        vals = [r[key] for r in rows if sel(r) and r.get(key) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    lat = [r["latency_ms"] for r in rows]
    out = {
        "n": len(rows), "n_answerable": len(ans), "n_unanswerable": len(un),
        "key_fact_recall": mean("key_fact_recall"), "kf_all": mean("kf_all"),
        "evidence_recall": mean("evidence_recall"), "citation_support": mean("citation_support"),
        "citation_valid": mean("citation_valid"), "auto_cited": mean("auto_cited"),
        "abstain_rate_answerable": round(sum(r["abstained"] for r in ans) / len(ans), 4) if ans else None,
        "abstain_rate_unanswerable": round(sum(r["abstained"] for r in un) / len(un), 4) if un else None,
        "latency_ms_p50": int(statistics.median(lat)) if lat else None,
        "latency_ms_mean": int(statistics.mean(lat)) if lat else None,
    }
    for group in ("type", "hops"):
        g = defaultdict(list)
        for r in ans:
            g[str(r[group])].append(r)
        out[f"by_{group}"] = {k: {"n": len(v), "kf_all": round(statistics.mean(x["kf_all"] for x in v), 4),
                                  "key_fact_recall": round(statistics.mean(x["key_fact_recall"] for x in v), 4),
                                  "evidence_recall": round(statistics.mean(
                                      [x["evidence_recall"] for x in v if x["evidence_recall"] is not None] or [0]), 4)}
                              for k, v in sorted(g.items())}
    return out
