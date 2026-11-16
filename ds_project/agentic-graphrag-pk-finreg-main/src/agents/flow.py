"""The systems under test (issues #30, #33, #34, #35, #44), all built on one runner.

The agentic GraphRAG flow is a LangGraph state graph:

    parse -> link -> traverse -> coverage --(covered)--> fuse -> synthesize -> END
                                         \\--(gaps)---> fallback (hybrid vector search) -> fuse

Guards: one synthesis retry at most (citation validator), a wall-clock budget per question (when it
runs out, the flow skips straight to synthesis with what it has), and a full trace in the Answer.

Systems (PROJECT_PLAN ablations):
    A0 dense RAG | A1 BM25+dense | A2 graph only | A3 no table metrics | A4 full | A5 no routing
    A6 hand-corrected KG (data/kg/kg_corrected.json) | A7 = A4 run with the 3B generator (--llm)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypedDict

from contracts.models import Answer, MetricTuple
from kg.graph import KG, KG_PATH

from .answer import CONTEXT_BUDGET, Context, fuse, synthesize
from .query import EntityLinker, ParsedQuery, parse_query
from .traverse import TraversalResult, traverse

ROOT = Path(__file__).resolve().parents[2]
STOP = frozenset(["a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be", "by", "with", "what", "which", "who", "whom", "how", "much", "many", "does", "do", "did", "can", "could", "should", "would", "will", "from", "at", "as", "that", "this", "these", "those", "it", "its", "their", "under", "per", "than", "any", "all", "if", "when", "where", "why", "about", "into", "over", "not", "no", "yes", "there", "has", "have", "had", "been", "being", "i", "we", "you", "me", "my", "our", "your"])


@dataclass(frozen=True)
class SystemConfig:
    name: str
    retrieval: str = "graph"  # dense | hybrid | graph
    vector_fallback: bool = True
    routing: bool = True  # False: always run graph and vector together (A5)
    use_metrics: bool = True
    kg_path: str = str(KG_PATH)
    max_hops: int = 2
    top_k: int = 8
    budget: int = CONTEXT_BUDGET
    time_budget_s: float = 120.0


SYSTEMS: dict[str, SystemConfig] = {
    "A0": SystemConfig("A0", retrieval="dense", vector_fallback=False),
    "A1": SystemConfig("A1", retrieval="hybrid", vector_fallback=False),
    "A2": SystemConfig("A2", vector_fallback=False),
    "A3": SystemConfig("A3", use_metrics=False),
    "A4": SystemConfig("A4"),
    "A5": SystemConfig("A5", routing=False),
    "A6": SystemConfig("A6", kg_path=str(ROOT / "data" / "kg" / "kg_corrected.json")),
    "A7": SystemConfig("A7"),
}


def content_terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9%]+", text.lower()) if w not in STOP and (len(w) > 3 or w.isdigit())]


def coverage(q: ParsedQuery, ctx_text: str, n_chunks: int, metrics: list[MetricTuple], res: TraversalResult | None):
    """Return (score in [0,1], list of gaps)."""
    gaps = []
    low = ctx_text.lower()
    terms = list(dict.fromkeys(content_terms(q.text)))
    hit = sum(1 for t in terms if t in low) / max(1, len(terms))
    if hit < 0.6:
        gaps.append(f"term coverage {hit:.2f}")
    if n_chunks < 2:
        gaps.append("fewer than 2 evidence chunks")
    if "fee" in q.intents and not metrics and not re.search(r"rs\.?\s?\d|%|free\b|pkr", low):
        gaps.append("fee asked but no amount in evidence")
    if "amendment" in q.intents and not (res and any(e["relation"] == "AMENDS" for e in res.edges)) \
            and not re.search(r"substitut|insert|omit|amend", low):
        gaps.append("amendment asked but no amendment evidence")
    if "documents" in q.intents and not re.search(r"cnic|document|nicop|certificate|form|proof", low):
        gaps.append("documents asked but none in evidence")
    for s in q.sections:
        if not re.search(rf"\b{re.escape(s.lower())}\b", low):
            gaps.append(f"section {s} not in evidence")
    return hit, gaps


class FlowState(TypedDict, total=False):
    question: str
    t0: float
    parsed: ParsedQuery
    docs: set
    seeds: list
    traversal: Any
    ranked: list
    metrics: list
    gaps: list
    coverage: float
    context: Context
    answer: str
    citations: list
    abstained: bool
    trace: list


class Runner:
    """Holds the shared resources (chunk store, retriever, KG, linker, LLM) for one system config."""

    def __init__(self, config: SystemConfig, llm, retriever=None, kg: KG | None = None):
        from retrieval.index import Retriever

        self.cfg = config
        self.llm = llm
        self.retriever = retriever or Retriever.load()
        self.store = self.retriever.store
        self.kg = kg
        from_disk = kg is None or getattr(kg, "from_disk", False)
        if config.retrieval == "graph" and self.kg is None:
            self.kg = KG.load(Path(config.kg_path))
        self.linker = (EntityLinker(self.kg, embedder=self.retriever.embedder, cache=from_disk and
                                    Path(config.kg_path).name == "kg.json") if self.kg else None)
        self._graph = self._compile() if config.retrieval == "graph" else None

    # -- nodes ----------------------------------------------------------------------------
    def _t(self, state: FlowState, step: str, **kw) -> None:
        state.setdefault("trace", []).append({"step": step, "t": round(time.time() - state["t0"], 3), **kw})

    def n_parse(self, state: FlowState) -> FlowState:
        q = parse_query(state["question"])
        state["parsed"] = q
        self._t(state, "parse", intents=q.intents, sections=q.sections, banks=q.banks, period=q.period,
                entities=q.entities)
        return state

    def n_link(self, state: FlowState) -> FlowState:
        q = state["parsed"]
        docs = self.linker.candidate_docs(q)
        seeds = self.linker.link(q, k=self.cfg.top_k, docs=docs)
        q.linked = seeds
        state["docs"], state["seeds"] = docs, seeds
        self._t(state, "link", docs=sorted(docs)[:10], seeds=[(s, round(v, 3)) for s, v in seeds])
        return state

    def n_traverse(self, state: FlowState) -> FlowState:
        q = state["parsed"]
        metric_kw = next((t for t in content_terms(q.text) if t in {"annual", "issuance", "withdrawal",
                                                                  "transfer", "opening", "amendment"}), "")
        res = traverse(self.kg, state["seeds"], max_hops=self.cfg.max_hops,
                       allow_superseded=bool(q.period or q.years), use_metrics=self.cfg.use_metrics,
                       metric_filter=metric_kw)
        sims = self.retriever.score_chunks(q.text, list(res.chunk_scores))
        top = max(res.chunk_scores.values(), default=1.0) or 1.0
        ranked = sorted(((c, 0.5 * s / top + 0.5 * sims.get(c, 0.0)) for c, s in res.chunk_scores.items()),
                        key=lambda x: -x[1])
        metrics = res.metrics if self.cfg.use_metrics else []
        if metrics:  # keep metrics whose row looks like the question
            qterms = set(content_terms(q.text))
            metrics = sorted(metrics, key=lambda m: -len(qterms & set(content_terms(m.entity + " " + m.metric))))
        state["traversal"], state["ranked"], state["metrics"] = res, ranked[: self.cfg.top_k * 2], metrics[:25]
        self._t(state, "traverse", visited=len(res.visited), paths=len(res.paths), chunks=len(ranked),
                metrics=len(metrics))
        return state

    def n_coverage(self, state: FlowState) -> FlowState:
        text = " ".join(self.store.by_id[c].text for c, _ in state["ranked"][:6] if c in self.store.by_id)
        text += " " + " ".join(f"{m.entity} {m.metric} {m.value}" for m in state["metrics"][:10])
        cov, gaps = coverage(state["parsed"], text, len(state["ranked"]), state["metrics"], state["traversal"])
        state["coverage"], state["gaps"] = cov, gaps
        self._t(state, "coverage", score=round(cov, 3), gaps=gaps)
        return state

    def route(self, state: FlowState) -> str:
        if time.time() - state["t0"] > self.cfg.time_budget_s:
            self._t(state, "guard", note="time budget exceeded, skipping fallback")
            return "fuse"
        if not self.cfg.routing:
            return "fallback"
        if self.cfg.vector_fallback and state["gaps"]:
            return "fallback"
        return "fuse"

    def n_fallback(self, state: FlowState) -> FlowState:
        q = state["parsed"]
        docs = state.get("docs") or None
        hits = self.retriever.hybrid(q.text, k=self.cfg.top_k, doc_filter=docs)
        if not hits and docs:
            hits = self.retriever.hybrid(q.text, k=self.cfg.top_k)
        # superseded bank schedules are dropped unless a period is asked for
        if self.kg and not (q.period or q.years):
            hits = [(c, s) for c, s in hits if not self.kg.is_superseded("doc:" + self.store.by_id[c].doc_id)]
        top = max((s for _, s in hits), default=1.0) or 1.0
        merged = dict(state["ranked"])
        for c, s in hits:
            merged[c] = max(merged.get(c, 0.0), 0.9 * s / top)
        state["ranked"] = sorted(merged.items(), key=lambda x: -x[1])[: self.cfg.top_k * 2]
        self._t(state, "fallback", added=[c for c, _ in hits][:8])
        return state

    def n_fuse(self, state: FlowState) -> FlowState:
        ctx = fuse(self.store, state["ranked"], state.get("metrics"), budget=self.cfg.budget)
        state["context"] = ctx
        self._t(state, "fuse", blocks=[c for c, _ in ctx.blocks], tokens=ctx.tokens)
        return state

    def n_synthesize(self, state: FlowState) -> FlowState:
        ans, cites, abst, tr = synthesize(self.llm, state["question"], state["context"])
        state["answer"], state["citations"], state["abstained"] = ans, cites, abst
        state.setdefault("trace", []).extend(tr)
        return state

    def _compile(self):
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(FlowState)
        for name in ("parse", "link", "traverse", "coverage", "fallback", "fuse", "synthesize"):
            g.add_node(name, getattr(self, f"n_{name}"))
        g.add_edge(START, "parse")
        g.add_edge("parse", "link")
        g.add_edge("link", "traverse")
        g.add_edge("traverse", "coverage")
        g.add_conditional_edges("coverage", self.route, {"fallback": "fallback", "fuse": "fuse"})
        g.add_edge("fallback", "fuse")
        g.add_edge("fuse", "synthesize")
        g.add_edge("synthesize", END)
        return g.compile()

    # -- public ---------------------------------------------------------------------------
    def retrieve_only(self, question: str) -> FlowState:
        """Everything up to the context, no LLM (used by evaluation of evidence recall and by tests)."""
        state: FlowState = {"question": question, "t0": time.time(), "trace": []}
        if self.cfg.retrieval in ("dense", "hybrid"):
            fn = self.retriever.dense if self.cfg.retrieval == "dense" else self.retriever.hybrid
            hits = fn(question, k=self.cfg.top_k * 2)
            state["ranked"], state["metrics"] = hits, []
            self._t(state, "retrieve", mode=self.cfg.retrieval, hits=[c for c, _ in hits][:10])
            return self.n_fuse(state)
        for step in (self.n_parse, self.n_link, self.n_traverse, self.n_coverage):
            state = step(state)
        if self.route(state) == "fallback":
            state = self.n_fallback(state)
        return self.n_fuse(state)

    def answer(self, question: str) -> Answer:
        t0 = time.time()
        if self.cfg.retrieval == "graph":
            state = self._graph.invoke({"question": question, "t0": t0, "trace": []})
        else:
            state = self.retrieve_only(question)
            state = self.n_synthesize(state)
        res: TraversalResult | None = state.get("traversal")
        sub = {}
        if res is not None:
            cited = set(state["citations"])
            sub = {"nodes": [{"id": n, "type": self.kg.node(n).type, "name": self.kg.node(n).canonical_name[:120],
                              "score": round(s, 3)} for n, s in list(res.visited.items())[:40]],
                   "edges": [e for e in res.edges if e["src"] in res.visited and e["dst"] in res.visited][:80],
                   "cited_chunks": sorted(cited)}
        ctx: Context = state["context"]
        self.last_context = ctx
        return Answer(text=state["answer"], citations=state["citations"], evidence_subgraph=sub,
                      abstained=state["abstained"], latency_ms=int((time.time() - t0) * 1000),
                      trace=state["trace"] + [{"step": "context", "blocks": [c for c, _ in ctx.blocks],
                                               "metrics": len(ctx.metrics), "tokens": ctx.tokens,
                                               "route": self.route_taken(state)}])

    def route_taken(self, state: FlowState) -> str:
        if self.cfg.retrieval != "graph":
            return self.cfg.retrieval
        return "graph+vector" if any(t["step"] == "fallback" for t in state.get("trace", [])) else "graph"


def make_runner(system: str, llm, retriever=None, kg: KG | None = None) -> Runner:
    cfg = SYSTEMS[system]
    return Runner(replace(cfg), llm, retriever=retriever, kg=kg)
