"""Build the KG (issues #23, #26, #27).

    python -m kg.build                       # rules only (+ LLM extractions if data/kg/llm_extractions.jsonl exists)
    python -m kg.build --no-embed-merge      # skip embedding-based merge proposals

Writes data/kg/kg.json, data/kg/merge_proposals.csv (for the manual review of the core entities)
and reports/kg_stats.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from contracts.models import Edge, Node
from jsonl_io import read_csv, read_jsonl

from .aliases import DOC_ALIASES, ENTITY_ALIASES, alias_index
from .graph import KG, KG_PATH, short_hash, slug
from .llm_extract import OBJECT_TYPE, text_sha
from .rules import build_rule_kg

ROOT = Path(__file__).resolve().parents[2]
LLM_OUT = ROOT / "data" / "kg" / "llm_extractions.jsonl"
MERGE_CSV = ROOT / "data" / "kg" / "merge_proposals.csv"
REVIEW_CSV = ROOT / "data" / "kg" / "merge_review.csv"  # human decisions: alias,canonical,type,accept

ENT_IDX = alias_index(ENTITY_ALIASES)
DOC_IDX = alias_index(DOC_ALIASES)


def clean_obj(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,;:\"'")
    s = re.sub(r"^(the|a|an|any|every|all)\s+", "", s, flags=re.IGNORECASE)
    return s


def canonical(obj: str, type_: str, reviewed: dict[tuple[str, str], str]) -> str:
    o = clean_obj(obj)
    low = o.lower()
    if (type_, low) in reviewed:
        return reviewed[(type_, low)]
    if type_ == "Entity":
        return ENT_IDX.get(low, ENT_IDX.get(low.rstrip("s"), low))
    if type_ == "RequiredDocument":
        for k, v in DOC_IDX.items():
            if low == k or re.search(rf"\b{re.escape(k)}\b", low):
                return v
        return low
    return o


def node_id_for(type_: str, name: str, scope: str) -> str:
    if type_ == "Entity":
        return f"ent:{slug(name)}"
    if type_ == "RequiredDocument":
        return f"doc_req:{slug(name)}"
    if type_ == "Condition":
        return f"cond:{short_hash(name.lower())}"
    return f"met:{short_hash(scope, name)}"  # metrics stay local to their provision


def load_reviewed() -> dict[tuple[str, str], str]:
    out = {}
    if REVIEW_CSV.exists():
        for r in read_csv(REVIEW_CSV):
            if r.get("accept", "").strip().lower() in {"1", "y", "yes", "true"}:
                out[(r["type"], r["alias"].lower())] = r["canonical"]
    return out


def owner_of_chunk(kg: KG) -> dict[str, str]:
    """child chunk id -> Provision/Product node that owns it."""
    own = {}
    for n in kg.nodes():
        if n.type in ("Provision", "Product"):
            for c in n.properties.get("chunk_ids", []):
                own.setdefault(c, n.node_id)
    return own


def merge_llm(kg: KG, path: Path = LLM_OUT) -> dict:
    if not path.exists():
        return {"llm_records": 0}
    reviewed = load_reviewed()
    owners = owner_of_chunk(kg)
    stats = Counter()
    by_sha, sha_of = {}, {}
    chunks_path = ROOT / "data" / "processed" / "chunks.jsonl"
    if chunks_path.exists():
        for c in read_jsonl(chunks_path):
            if c["parent_id"]:
                s = text_sha(c["text"])
                by_sha.setdefault(s, c["chunk_id"])
                sha_of[c["chunk_id"]] = s
    for r in read_jsonl(path):
        stats["records"] += 1
        sha = r.get("text_sha")
        if sha and sha_of and sha_of.get(r["chunk_id"]) != sha:  # chunk ids moved since extraction
            if sha not in by_sha:
                stats["stale_chunk"] += 1
                continue
            r["chunk_id"] = by_sha[sha]
            stats["remapped"] += 1
        src = owners.get(r["chunk_id"])
        if src is None:
            stats["no_owner"] += 1
            continue
        for f in r["facts"]:
            type_ = OBJECT_TYPE[f["relation"]]
            name = canonical(f["object"], type_, reviewed)
            if not name or len(name) < 2:
                continue
            nid = node_id_for(type_, name, src)
            props = {"evidence": f["evidence"]} if type_ in ("Metric", "Condition") else {}
            if type_ == "Metric":
                props.update({"value": name, "doc_id": r["doc_id"], "page": r["page"]})
            alias = clean_obj(f["object"])
            kg.add_node(Node(node_id=nid, type=type_, canonical_name=name,
                             aliases=[alias] if alias.lower() != name.lower() else [], properties=props))
            kg.add_edge(Edge(src=src, relation=f["relation"], dst=nid, chunk_id=r["chunk_id"], section=r["section"],
                             page=int(r["page"]), extractor=f"llm:{r['model']}", confidence=0.7))
            stats[f"edge_{f['relation']}"] += 1
    return {"llm_records": stats["records"], **dict(stats)}


def embedding_merge_proposals(kg: KG, threshold: float = 0.9) -> list[dict]:
    """Propose merges among Entity / RequiredDocument nodes by bge-small cosine similarity."""
    import numpy as np

    from retrieval.index import Embedder

    props = []
    emb = Embedder()
    for type_ in ("Entity", "RequiredDocument"):
        nodes = [n for n in kg.nodes(type_) if n.properties.get("kind") != "bank"]
        if len(nodes) < 2:
            continue
        vec = emb.docs([n.canonical_name for n in nodes])
        sim = vec @ vec.T
        deg = {n.node_id: kg.degree(n.node_id) for n in nodes}
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if sim[i, j] >= threshold:
                    a, b = nodes[i], nodes[j]
                    keep, drop = (a, b) if deg[a.node_id] >= deg[b.node_id] else (b, a)
                    props.append({"type": type_, "alias": drop.canonical_name, "canonical": keep.canonical_name,
                                  "similarity": round(float(sim[i, j]), 3), "alias_degree": deg[drop.node_id],
                                  "canonical_degree": deg[keep.node_id], "accept": ""})
        del vec, sim
        np.random.seed(0)
    props.sort(key=lambda p: -(p["alias_degree"] + p["canonical_degree"]))
    return props


def apply_merges(kg: KG, reviewed: dict[tuple[str, str], str]) -> int:
    """Collapse nodes the reviewer accepted: alias node's edges are moved onto the canonical node."""
    by_name = defaultdict(dict)
    for n in kg.nodes():
        if n.type in ("Entity", "RequiredDocument"):
            by_name[n.type][n.canonical_name.lower()] = n.node_id
    merged = 0
    for (type_, alias), canon in reviewed.items():
        a = by_name[type_].get(alias)
        c = by_name[type_].get(canon.lower())
        if not a or not c or a == c:
            continue
        for e in kg.in_edges(a):
            kg.add_edge(e.model_copy(update={"dst": c}))
        for e in kg.out_edges(a):
            kg.add_edge(e.model_copy(update={"src": c}))
        cn = kg.node(c)
        cn.aliases = sorted(set(cn.aliases) | {kg.node(a).canonical_name} | set(kg.node(a).aliases))
        kg.g.remove_node(a)
        merged += 1
    return merged


def core_entities(kg: KG, n: int = 100) -> list[dict]:
    nodes = [x for x in kg.nodes() if x.type in ("Entity", "RequiredDocument")]
    nodes.sort(key=lambda x: -kg.degree(x.node_id))
    return [{"node_id": x.node_id, "type": x.type, "name": x.canonical_name, "degree": kg.degree(x.node_id),
             "aliases": "; ".join(x.aliases)} for x in nodes[:n]]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed-merge", action="store_true")
    ap.add_argument("--llm", type=Path, default=LLM_OUT)
    args = ap.parse_args(argv)
    kg = build_rule_kg()
    llm_stats = merge_llm(kg, args.llm)
    merged = apply_merges(kg, load_reviewed())
    proposals = [] if args.no_embed_merge else embedding_merge_proposals(kg)
    MERGE_CSV.parent.mkdir(parents=True, exist_ok=True)
    if proposals:
        with open(MERGE_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(proposals[0]))
            w.writeheader()
            w.writerows(proposals)
    core = core_entities(kg)
    if core:
        with open(ROOT / "data" / "kg" / "core_entities.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(core[0]))
            w.writeheader()
            w.writerows(core)
    kg.save(KG_PATH)
    missing_prov = sum(1 for e in kg.edges() if not e.chunk_id)
    stats = {**kg.stats(), "llm": llm_stats, "reviewed_merges_applied": merged,
             "merge_proposals": len(proposals), "edges_without_chunk": missing_prov}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "kg_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
