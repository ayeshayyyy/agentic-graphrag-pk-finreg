"""Pydantic contracts passed between workstreams (see PROJECT_PLAN.md, section 5)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Regulator = Literal["SBP", "SECP", "FBR", "BANK"]
AcquiredVia = Literal["scraped", "manual"]
DocStatus = Literal["active", "superseded", "unknown"]
NodeType = Literal[
    "Entity",
    "Product",
    "Condition",
    "RequiredDocument",
    "Metric",
    "Regulator",
    "Regulation",
    "Provision",
]
Relation = Literal[
    "REQUIRES_DOC",
    "CONDITIONED_ON",
    "GOVERNED_BY",
    "APPLIES_TO",
    "EXCEPTED_IF",
    "LIMIT_SET_TO",
    "AMENDS",
    "SUPERSEDES",
    "PART_OF",  # structural: Provision -> Regulation, Product -> Regulation (docs/ontology.md)
]


class Candidate(BaseModel):
    """A document found by a scraper's discover() step, not yet downloaded."""

    regulator: Regulator
    publisher: str
    title: str
    source_url: str
    listing_url: str
    doc_type: str
    language: str = "en"
    version_date: str = ""


class SourceDoc(BaseModel):
    """One row of data/raw/manifest.csv."""

    doc_id: str
    regulator: Regulator
    publisher: str
    title: str
    source_url: str
    listing_url: str
    retrieved_at: str
    sha256: str
    version_date: str = ""
    doc_type: str
    language: str = "en"
    status: DocStatus = "unknown"
    acquired_via: AcquiredVia
    licence_note: str = ""
    path: str


class Chunk(BaseModel):
    chunk_id: str
    parent_id: str | None = None
    doc_id: str
    section: str
    pages: list[int]
    text: str
    token_count: int


class MetricTuple(BaseModel):
    entity: str
    metric: str
    value: str
    unit: str = ""
    year_or_limit: str = ""
    chunk_id: str | None = None
    doc_id: str
    table_id: str
    page: int


class Node(BaseModel):
    node_id: str
    type: NodeType
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    src: str
    relation: Relation
    dst: str
    chunk_id: str
    section: str
    page: int
    extractor: str
    confidence: float = Field(ge=0.0, le=1.0)
    effective_date: str = ""
    logic_group: str = ""


class QAItem(BaseModel):
    qa_id: str
    question: str
    answer: str
    key_facts: list[str]
    evidence_spans: list[dict[str, Any]]
    gold_path: list[str] = Field(default_factory=list)
    type: str
    hops: int
    answerable: bool = True
    split: Literal["seed", "dev", "test"]


class RetrievedContext(BaseModel):
    paths: list[list[str]] = Field(default_factory=list)
    metrics: list[MetricTuple] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    route_taken: str


class RunRecord(BaseModel):
    """One evaluation run (issue #41): every number in the paper traces to one of these."""

    run_id: str
    system: str
    split: Literal["seed", "dev", "test"]
    llm: str
    kg_path: str = ""
    git_commit: str = ""
    created_at: str
    n_items: int
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    answers_path: str = ""


class Answer(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)
    evidence_subgraph: dict[str, Any] = Field(default_factory=dict)
    abstained: bool = False
    trace: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: int = 0
