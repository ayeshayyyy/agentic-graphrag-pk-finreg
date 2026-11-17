"""Query parser and entity linker (issue #28). CPU only: rules + alias dictionary + embedding search.

Resolves #61 without an LLM call: the parser output is a typed pydantic object, so there is nothing
for a small model to get wrong here, and the LLM budget goes to synthesis.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from kg.aliases import DOC_ALIASES, ENTITY_ALIASES, alias_index
from kg.graph import KG, slug

ROOT = Path(__file__).resolve().parents[2]
NODE_VEC = ROOT / "data" / "index" / "node_vectors.npy"
NODE_IDS = ROOT / "data" / "index" / "node_ids.json"
LINKABLE = ("Provision", "Product", "Entity", "RequiredDocument", "Regulation")

BANKS = {"hbl": "HBL", "habib bank": "HBL", "meezan": "Meezan Bank"}
REGULATORS = {"fbr": "FBR", "federal board of revenue": "FBR", "sbp": "SBP", "state bank": "SBP",
              "secp": "SECP", "securities and exchange": "SECP"}
DOC_HINTS = {
    "income tax ordinance": "Income Tax Ordinance", "ordinance": "Income Tax Ordinance", "ito": "Income Tax Ordinance",
    "income tax rules": "Income Tax Rules", "rules, 2002": "Income Tax Rules",
    "finance act": "Finance Act",
    "prudential regulation": "Prudential Regulations", "consumer financing": "Consumer Financing",
    "consumer finance": "Consumer Financing", "sme financing": "Small & Medium Enterprise",
    "sme finance": "Small & Medium Enterprise", "small and medium": "Small & Medium Enterprise",
    "corporate / commercial": "Corporate / Commercial", "corporate/commercial": "Corporate / Commercial",
    "corporate and commercial": "Corporate / Commercial", "circular": "Circular",
    "aml": "AML", "anti-money laundering": "AML", "money laundering": "AML", "fair treatment": "Fair Treatment",
    "business conduct": "Business Conduct", "distribution of dividend": "Distribution of Dividends",
    "dividends regulations": "Distribution of Dividends", "companies regulations": "Companies Regulations",
    "schedule of charges": "SOBC", "sobc": "SOBC", "bank charges": "SOBC", "islamic": "ISOBC", "isobc": "ISOBC",
}
SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}[A-Z]{0,4})\b", re.IGNORECASE)
SBP_REG_RE = re.compile(r"\b(?:regulation\s+|PR\s+)?([ROG]-\d{1,2})\b")  # SBP Prudential Regulations "R-8"
RULE_RE = re.compile(r"\brule\s*(\d{1,3}[A-Z]{0,4})\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(20\d{2})\b")
HALF_RE = re.compile(r"\b(jan(?:uary)?\s*(?:to|-|–)\s*jun(?:e)?|jul(?:y)?\s*(?:to|-|–)\s*dec(?:ember)?|h1|h2)\b", re.IGNORECASE)
FEE_WORDS = re.compile(r"\b(fee|fees|charge|charges|commission|cost|how much|rate|price|rs\.?|pkr|tariff)\b", re.IGNORECASE)
AMEND_WORDS = re.compile(r"\b(amend\w*|substitut\w*|changed?|insert\w*|omit\w*|before|previous|new rate)\b", re.IGNORECASE)
DOC_WORDS = re.compile(r"\b(documents?|required|requirements?|need to (?:provide|submit)|cnic|nicop|proof)\b", re.IGNORECASE)


class ParsedQuery(BaseModel):
    text: str
    banks: list[str] = Field(default_factory=list)
    regulators: list[str] = Field(default_factory=list)
    doc_hints: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    years: list[str] = Field(default_factory=list)
    period: str = ""
    intents: list[str] = Field(default_factory=list)  # fee | amendment | documents | definition | general
    entities: list[str] = Field(default_factory=list)  # canonical Entity / RequiredDocument names
    linked: list[tuple[str, float]] = Field(default_factory=list)  # (node_id, score)


def parse_query(text: str) -> ParsedQuery:
    low = text.lower()
    q = ParsedQuery(text=text)
    q.banks = sorted({v for k, v in BANKS.items() if re.search(rf"\b{k}\b", low)})
    q.regulators = sorted({v for k, v in REGULATORS.items() if k in low})
    q.doc_hints = sorted({v for k, v in DOC_HINTS.items() if k in low})
    q.sections = list(dict.fromkeys([m.upper() for m in SECTION_RE.findall(text)] + SBP_REG_RE.findall(text)))
    q.rules = list(dict.fromkeys(m.upper() for m in RULE_RE.findall(text)))
    q.years = list(dict.fromkeys(YEAR_RE.findall(text)))
    h = HALF_RE.search(text)
    if h and q.years:
        half = "H1" if h.group(1).lower().startswith(("jan", "h1")) else "H2"
        q.period = f"{q.years[-1]}-{half}"
    if FEE_WORDS.search(text):
        q.intents.append("fee")
    if AMEND_WORDS.search(text):
        q.intents.append("amendment")
    if DOC_WORDS.search(text):
        q.intents.append("documents")
    if re.search(r"\b(what is meant by|define|definition|means)\b", low):
        q.intents.append("definition")
    if not q.intents:
        q.intents.append("general")
    ents = alias_index(ENTITY_ALIASES)
    docs = alias_index(DOC_ALIASES)
    found = []
    for idx in (ents, docs):
        for alias, canon in sorted(idx.items(), key=lambda x: -len(x[0])):
            if len(alias) > 3 and re.search(rf"\b{re.escape(alias)}\b", low) and canon not in found:
                found.append(canon)
    q.entities = found
    return q


class EntityLinker:
    """Links a parsed query to KG nodes: exact section numbers, alias names, then embedding similarity."""

    def __init__(self, kg: KG, embedder=None, vectors: np.ndarray | None = None, ids: list[str] | None = None,
                 cache: bool = False):
        self.cache = cache  # only for the KG on disk; in-memory test graphs must not overwrite data/index
        self.kg = kg
        self._embedder = embedder
        self.ids = ids
        self.vectors = vectors
        self.by_doc_title = {}
        for n in kg.nodes("Regulation"):
            self.by_doc_title[n.node_id] = n.canonical_name

    @property
    def embedder(self):
        if self._embedder is None:
            from retrieval.index import Embedder

            self._embedder = Embedder()
        return self._embedder

    def _node_text(self, n) -> str:
        if n.type == "Provision":
            return f"{n.properties.get('title', '')} ({self.by_doc_title.get('doc:' + n.properties['doc_id'], '')})"
        if n.type == "Product":
            return " > ".join(n.properties.get("path", [])) or n.canonical_name
        return n.canonical_name

    def ensure_vectors(self) -> None:
        cache = self.cache
        if self.vectors is not None:
            return
        if cache and NODE_VEC.exists() and NODE_IDS.exists():
            ids = json.loads(NODE_IDS.read_text())
            if all(i in self.kg.g for i in ids[:50]) and len(ids) == sum(1 for n in self.kg.nodes() if n.type in LINKABLE):
                self.ids, self.vectors = ids, np.load(NODE_VEC)
                return
        nodes = [n for n in self.kg.nodes() if n.type in LINKABLE]
        self.ids = [n.node_id for n in nodes]
        self.vectors = self.embedder.docs([self._node_text(n) for n in nodes])
        if cache:
            NODE_VEC.parent.mkdir(parents=True, exist_ok=True)
            np.save(NODE_VEC, self.vectors)
            NODE_IDS.write_text(json.dumps(self.ids))

    def candidate_docs(self, q: ParsedQuery) -> set[str]:
        """Regulation doc_ids the query points at (empty = no restriction)."""
        out = set()
        for n in self.kg.nodes("Regulation"):
            p = n.properties
            title = n.canonical_name.lower()
            hit = False
            if q.banks and p.get("publisher") in q.banks:
                hit = True
                if "ISOBC" in q.doc_hints and p.get("family") != "islamic":
                    hit = False
            for h in q.doc_hints:
                if h in ("SOBC", "ISOBC"):
                    hit = hit or (p.get("regulator") == "BANK" and (h == "SOBC" or p.get("family") == "islamic")
                                  and (not q.banks or p.get("publisher") in q.banks))
                elif h.lower() in title:
                    if h == "Finance Act" and q.years:
                        hit = hit or any(y in title for y in q.years)
                    else:
                        hit = True
            if q.regulators and p.get("regulator") in q.regulators and not q.doc_hints:
                hit = True
            if hit:
                out.add(p["doc_id"])
        return out

    def link(self, q: ParsedQuery, k: int = 8, docs: set[str] | None = None) -> list[tuple[str, float]]:
        docs = docs if docs is not None else self.candidate_docs(q)
        scored: dict[str, float] = {}
        # 1) explicit section numbers -> provisions (in the Ordinance unless a doc is named)
        for num in q.sections + q.rules:
            for n in self.kg.nodes("Provision"):
                if n.properties.get("number", "").upper() == num and (not docs or n.properties["doc_id"] in docs):
                    is_ito = "Ordinance" in self.by_doc_title.get("doc:" + n.properties["doc_id"], "")
                    want_rules = bool(q.rules) and num in q.rules
                    bonus = 0.05 if (is_ito and not want_rules) else 0.0
                    scored[n.node_id] = max(scored.get(n.node_id, 0), 1.0 + bonus)
        # 2) alias-matched entities / documents
        for name in q.entities:
            for prefix in ("ent:", "doc_req:"):
                nid = prefix + slug(name)
                if nid in self.kg.g:
                    scored[nid] = max(scored.get(nid, 0), 0.9)
        # 3) embedding similarity over node names
        self.ensure_vectors()
        qv = self.embedder.query(q.text)
        sims = self.vectors @ qv
        order = np.argsort(-sims)
        taken = 0
        for i in order[: 400]:
            nid = self.ids[i]
            n = self.kg.node(nid)
            d = n.properties.get("doc_id")
            if docs and d and d not in docs:
                continue
            if self.kg.is_superseded(nid) and not q.period and not q.years:
                continue
            if (q.period and n.type in ("Product", "Regulation")
                    and self.kg.node(f"doc:{d}").properties.get("version_date") != q.period):
                continue
            scored[nid] = max(scored.get(nid, 0), float(sims[i]))
            taken += 1
            if taken >= k:
                break
        return sorted(scored.items(), key=lambda x: -x[1])[:k]
