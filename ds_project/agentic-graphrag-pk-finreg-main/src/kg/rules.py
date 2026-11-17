"""Rule-based KG pass (issue #23): structure -> Regulation/Provision/Product nodes, bank tables ->
LIMIT_SET_TO metric edges, amendment history -> AMENDS edges, schedule periods -> SUPERSEDES.

Every edge carries provenance (chunk_id, section, page, extractor, confidence); see docs/ontology.md.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from contracts.models import Edge, MetricTuple, Node

from .graph import KG, short_hash, slug

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"

REGULATORS = {
    "FBR": "Federal Board of Revenue",
    "SBP": "State Bank of Pakistan",
    "SECP": "Securities and Exchange Commission of Pakistan",
}
FOOTNOTE_AMEND = re.compile(
    r"(substitut\w*|insert\w*|add\w*|omit\w*|re-?number\w*)\b[^.\n]{0,120}?\bFinance\s+Act,?\s*(\d{4})", re.IGNORECASE
)
ACT_SECTION_REF = re.compile(r"\b(?:in|for|after|before|of)\s+section\s+(\d{1,3}[A-Z]{0,4})\b")
WEF = re.compile(r"with effect from (?:the )?([^,;.]{4,40}?\d{4})", re.IGNORECASE)
SBP_REG = re.compile(r"^Regulation (?:[ROG]-)?\d{1,3}\b")  # "Regulation R-8", AML "Regulation 2"
MARKER = re.compile(r"^(?:Part [A-Z]:|[A-Z]|\d{1,2}|[a-z]|[ivx]+)\s+")


SBP_REF = re.compile(r"\b(?:regulation\s+|PR\s+)?([ROG])\s*-\s*(\d{1,2})\b", re.IGNORECASE)
SBP_MIN_OVERLAP = 0.3
STOP = {"the", "and", "for", "with", "that", "this", "from", "shall", "have", "been", "will", "such", "their", "which",
        "under", "other", "these", "into", "than", "banks", "bank", "dfis", "regulation", "regulations",
        "prudential", "circular", "letter", "state", "pakistan", "please", "refer", "amended", "following", "para",
        "also"}


def sbp_family(text: str) -> str:
    t = text.lower()
    if re.search(r"corporate|commercial banking", t):
        return "corporate"
    if "consumer" in t:
        return "consumer"
    if re.search(r"\bsmes?\b|small (?:&|and) medium", t):
        return "sme"
    return ""


def sbp_booklet(d: dict) -> str:
    """Family of an SBP Prudential Regulations booklet ("" for circulars and other SBP documents)."""
    if d["regulator"] != "SBP" or d["doc_type"] != "regulation" or not d["title"].startswith("Prudential Regulations"):
        return ""
    return sbp_family(d["title"])


def content_words(text: str) -> set[str]:
    return {w[:7] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOP}


def load_docs() -> dict[str, dict]:
    with open(PROC / "documents.csv", encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bank_family(title: str) -> str:
    return "islamic" if re.search(r"\bI-?SOBC\b|Islamic", title, re.IGNORECASE) else "conventional"


def period_key(doc: dict) -> str:
    v = doc.get("version_date") or ""
    if re.fullmatch(r"\d{4}", v):  # "2025" with a Jan-Jun date range in the title
        v += "-H1" if re.search(r"01\.01\.|January", doc["title"]) else "-H2"
    return v


def section_of(path: list[str]) -> tuple[list[str], str | None]:
    """Return (path up to the section element, section number) for a statute unit path."""
    for i, p in enumerate(path):
        if p.startswith("s."):
            return path[: i + 1], p[2:].split()[0]
        if p.startswith("Regulation ") and SBP_REG.match(p):  # SBP Prudential Regulations: "Regulation R-8 ..."
            return path[: i + 1], p.split()[1]
    return [p for p in path if p != "footnotes"], None


def provision_id(doc_id: str, sec_path: list[str], number: str | None) -> str:
    sched = next((p for p in sec_path if p.startswith("schedule:")), "")
    tag = (slug(sched.split(":", 1)[1].split()[0]) + ":") if sched else ""
    if number:
        return f"prov:{doc_id}:{tag}{number}"
    return f"prov:{doc_id}:{tag}{short_hash(*sec_path)}"


class RuleBuilder:
    def __init__(self) -> None:
        self.kg = KG()
        self.docs = load_docs()
        self.first_chunk: dict[str, tuple[str, int]] = {}
        self.finance_acts: dict[str, str] = {}  # year -> doc_id
        for d in self.docs.values():
            m = re.match(r"Finance Act,?\s*(\d{4})", d["title"])
            if m:
                self.finance_acts[m.group(1)] = d["doc_id"]
        self.ito = next((d for d, r in self.docs.items() if r["title"].startswith("Income Tax Ordinance")), None)

    def edge(self, src, rel, dst, chunk_id, section, page, extractor, conf=1.0, eff="") -> None:
        self.kg.add_edge(Edge(src=src, relation=rel, dst=dst, chunk_id=chunk_id or "", section=section,
                              page=int(page), extractor=extractor, confidence=conf, effective_date=eff))

    # -- documents ------------------------------------------------------------------------
    def add_documents(self, units: list[dict]) -> None:
        for u in units:
            if u["meta"].get("chunk_id") and u["doc_id"] not in self.first_chunk:
                self.first_chunk[u["doc_id"]] = (u["meta"]["chunk_id"], u["pages"][0])
        for code, name in REGULATORS.items():
            self.kg.add_node(Node(node_id=f"reg:{code}", type="Regulator", canonical_name=name, aliases=[code]))
        status = self._statuses()
        for doc_id, d in self.docs.items():
            if doc_id not in self.first_chunk:
                continue
            props = {"doc_id": doc_id, "title": d["title"], "doc_type": d["doc_type"],
                     "version_date": period_key(d) if d["regulator"] == "BANK" else d.get("version_date", ""),
                     "regulator": d["regulator"], "publisher": d["publisher"], "status": status.get(doc_id, "active")}
            if d["regulator"] == "BANK":
                props["family"] = bank_family(d["title"])
            self.kg.add_node(Node(node_id=f"doc:{doc_id}", type="Regulation", canonical_name=d["title"],
                                  properties=props))
            cid, page = self.first_chunk[doc_id]
            if d["regulator"] == "BANK":
                bank = f"ent:{slug(d['publisher'])}"
                self.kg.add_node(Node(node_id=bank, type="Entity", canonical_name=d["publisher"],
                                      properties={"kind": "bank"}))
                self.edge(f"doc:{doc_id}", "GOVERNED_BY", bank, cid, d["title"], page, "rules:structure")
            else:
                self.edge(f"doc:{doc_id}", "GOVERNED_BY", f"reg:{d['regulator']}", cid, d["title"], page,
                          "rules:structure")

    def _statuses(self) -> dict[str, str]:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for d in self.docs.values():
            if d["regulator"] == "BANK":
                groups[(d["publisher"], bank_family(d["title"]))].append(d)
        out = {}
        for docs in groups.values():
            latest = max(period_key(d) for d in docs)
            for d in docs:
                out[d["doc_id"]] = "active" if period_key(d) == latest else "superseded"
        return out

    def add_supersedes(self) -> None:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for d in self.docs.values():
            if d["regulator"] == "BANK" and "addendum" not in d["title"].lower() and d["doc_id"] in self.first_chunk:
                groups[(d["publisher"], bank_family(d["title"]))].append(d)
            elif d["regulator"] == "SBP" and sbp_booklet(d) and d["doc_id"] in self.first_chunk:
                groups[("SBP", sbp_booklet(d))].append(d)  # editions of one Prudential Regulations booklet
        for docs in groups.values():
            by_period: dict[str, list[dict]] = defaultdict(list)
            for d in docs:
                by_period[period_key(d)].append(d)
            periods = sorted(by_period)
            for older, newer in itertools.pairwise(periods):
                for n in by_period[newer]:
                    for o in by_period[older]:
                        cid, page = self.first_chunk[n["doc_id"]]
                        self.edge(f"doc:{n['doc_id']}", "SUPERSEDES", f"doc:{o['doc_id']}", cid, n["title"],
                                  page, "rules:period", eff=newer)

    # -- statutes -------------------------------------------------------------------------
    def add_provisions(self, units: list[dict]) -> dict[str, str]:
        """Return unit_id -> provision node id."""
        u2p: dict[str, str] = {}
        for u in units:
            if u["family"] != "statute":
                continue
            sec_path, number = section_of(u["path"])
            pid = provision_id(u["doc_id"], sec_path, number)
            u2p[u["unit_id"]] = pid
            if pid not in self.kg.g:
                title = sec_path[-1] if sec_path else u["doc_id"]
                self.kg.add_node(Node(
                    node_id=pid, type="Provision", canonical_name=f"{self.docs[u['doc_id']]['title']} {title}",
                    aliases=[title],
                    properties={"doc_id": u["doc_id"], "number": number or "", "title": title,
                                "path": sec_path, "pages": u["pages"], "chunk_ids": []}))
                if u["meta"].get("chunk_id"):
                    self.edge(pid, "PART_OF", f"doc:{u['doc_id']}", u["meta"]["chunk_id"], " > ".join(sec_path),
                              u["pages"][0], "rules:structure")
            n = self.kg.node(pid)
            if u["meta"].get("chunk_id") and u["meta"]["chunk_id"] not in n.properties["chunk_ids"]:
                n.properties["chunk_ids"].append(u["meta"]["chunk_id"])
            n.properties["pages"] = sorted(set(n.properties["pages"]) | set(u["pages"]))
        return u2p

    def add_amendments(self, units: list[dict], u2p: dict[str, str]) -> None:
        for u in units:
            if u["family"] != "statute" or not u["meta"].get("chunk_id"):
                continue
            cid, page = u["meta"]["chunk_id"], u["pages"][0]
            if u["kind"] == "footnote":
                target = u2p.get(u["unit_id"])
                if not target or not self.kg.node(target).properties.get("number"):
                    continue
                for m in FOOTNOTE_AMEND.finditer(u["text"]):
                    act = self.finance_acts.get(m.group(2))
                    if act and f"doc:{act}" in self.kg.g:
                        self.edge(f"doc:{act}", "AMENDS", target, cid, u["section"], page,
                                  "rules:amend-footnote", 0.9, eff=m.group(2))
                continue
            # Finance Act sections that amend the Ordinance: "in section 7B, ..."
            year = next((y for y, d in self.finance_acts.items() if d == u["doc_id"]), None)
            if not year or not self.ito:
                continue
            sec_title = next((p for p in u["path"] if p.startswith("s.")), "")
            if "Income Tax Ordinance" not in sec_title:
                continue
            src = u2p[u["unit_id"]]
            wef = WEF.search(u["text"])
            for num in dict.fromkeys(ACT_SECTION_REF.findall(u["text"])):
                target = f"prov:{self.ito}:{num}"
                if target in self.kg.g:
                    self.edge(src, "AMENDS", target, cid, u["section"], page, "rules:amend-act", 0.9,
                              eff=wef.group(1) if wef else year)

    def add_sbp_amendments(self, units: list[dict], u2p: dict[str, str]) -> None:
        """SBP circulars -> the Prudential Regulation they amend ("R-8 of Prudential Regulations for
        Corporate / Commercial Banking"). Regulation numbers were renumbered across booklet editions, so
        an edge is kept only when the circular paragraph shares enough wording with the target regulation;
        the overlap is the edge confidence."""
        booklets = {}
        for doc_id, d in sorted(self.docs.items(), key=lambda x: x[1].get("version_date", "")):
            if sbp_booklet(d):
                booklets[sbp_booklet(d)] = doc_id  # latest edition wins
        prov_text: dict[str, set[str]] = defaultdict(set)
        for u in units:
            if u["unit_id"] in u2p and self.docs[u["doc_id"]]["doc_type"] == "regulation":
                prov_text[u2p[u["unit_id"]]] |= content_words(u["text"])
        for u in units:
            d = self.docs[u["doc_id"]]
            if d["regulator"] != "SBP" or d["doc_type"] != "circular" or not u["meta"].get("chunk_id"):
                continue
            words = content_words(u["text"])
            for m in SBP_REF.finditer(u["text"]):
                window = u["text"][max(0, m.start() - 40): m.end() + 140]
                fam = sbp_family(window) or sbp_family(d["title"])
                target = f"prov:{booklets.get(fam)}:{m.group(1).upper()}-{m.group(2)}"
                if fam not in booklets or target not in self.kg.g or not words:
                    continue
                overlap = len(words & prov_text[target]) / len(words)
                if overlap >= SBP_MIN_OVERLAP:
                    self.edge(u2p[u["unit_id"]], "AMENDS", target, u["meta"]["chunk_id"], u["section"],
                              u["pages"][0], "rules:amend-circular", round(overlap, 2), eff=d["version_date"])

    # -- bank tables ----------------------------------------------------------------------
    def add_products(self, units: list[dict], metrics: list[MetricTuple]) -> None:
        chunk_of_unit = {u["unit_id"]: u["meta"].get("chunk_id") for u in units}
        row_units = {}
        for u in units:
            if u["family"] == "bank":
                row_units.setdefault(u["meta"].get("chunk_id"), u)
        products: dict[tuple, str] = {}
        for u in units:
            if u["family"] != "bank":
                continue
            key = (u["doc_id"], tuple(u["path"][:3]))
            if key in products:
                continue
            name = MARKER.sub("", u["path"][min(2, len(u["path"]) - 1)]).strip()
            pid = f"prod:{u['doc_id']}:{short_hash(*u['path'][:3])}"
            products[key] = pid
            d = self.docs[u["doc_id"]]
            self.kg.add_node(Node(node_id=pid, type="Product", canonical_name=f"{d['publisher']} {name}",
                                  aliases=[name],
                                  properties={"doc_id": u["doc_id"], "path": u["path"][:3], "pages": u["pages"],
                                              "chunk_ids": [chunk_of_unit[u["unit_id"]]]}))
            cid = chunk_of_unit[u["unit_id"]]
            self.edge(pid, "PART_OF", f"doc:{u['doc_id']}", cid, " > ".join(u["path"]), u["pages"][0],
                      "rules:structure")
            self.edge(pid, "GOVERNED_BY", f"ent:{slug(d['publisher'])}", cid, " > ".join(u["path"]),
                      u["pages"][0], "rules:structure")
        unit_path = {u["meta"].get("chunk_id"): u for u in units if u["family"] == "bank"}
        for m in metrics:
            row = unit_path.get(m.chunk_id)
            entity_path = m.entity.split(" | ", 1)[-1].split(" > ")
            pid = products.get((m.doc_id, tuple(entity_path[:3])))
            if pid is None and row is not None:
                pid = products.get((m.doc_id, tuple(row["path"][:3])))
            if pid is None:
                continue
            mid = f"met:{short_hash(m.doc_id, m.entity, m.metric, m.value, m.table_id)}"
            row_label = entity_path[-1]
            self.kg.add_node(Node(node_id=mid, type="Metric", canonical_name=f"{row_label} | {m.metric}: {m.value}",
                                  properties={**m.model_dump(), "row": row_label}))
            self.edge(pid, "LIMIT_SET_TO", mid, m.chunk_id, m.entity.split(" | ", 1)[-1], m.page,
                      "rules:table")
            p = self.kg.node(pid)
            if m.chunk_id and m.chunk_id not in p.properties["chunk_ids"]:
                p.properties["chunk_ids"].append(m.chunk_id)


def build_rule_kg() -> KG:
    units = load_jsonl(PROC / "units.jsonl")
    metrics = [MetricTuple.model_validate(m) for m in load_jsonl(PROC / "metrics.jsonl")]
    b = RuleBuilder()
    b.add_documents(units)
    b.add_supersedes()
    u2p = b.add_provisions(units)
    b.add_amendments(units, u2p)
    b.add_sbp_amendments(units, u2p)
    b.add_products(units, metrics)
    return b.kg
