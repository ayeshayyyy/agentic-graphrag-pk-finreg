"""Graph traversal (issue #29): 2-3 hops from linked seed nodes with a hub penalty, skipping
superseded regulations unless the question names a period/year.

Scores decay per hop and are divided by log(degree) so hubs (a Regulation with 1,000 PART_OF
edges) don't flood the context. Returns ranked paths, metric tuples and evidence chunk ids.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from contracts.models import MetricTuple
from kg.graph import KG

# relations worth following, with a weight; PART_OF/GOVERNED_BY lead to hubs and are cheap context only
REL_WEIGHT = {
    "LIMIT_SET_TO": 1.0, "REQUIRES_DOC": 1.0, "CONDITIONED_ON": 0.9, "EXCEPTED_IF": 0.9, "APPLIES_TO": 0.8,
    "AMENDS": 0.9, "SUPERSEDES": 0.6, "PART_OF": 0.3, "GOVERNED_BY": 0.2,
}
NO_EXPAND = {"Regulator", "Regulation"}  # don't walk out of hubs


@dataclass
class TraversalResult:
    paths: list[list[str]] = field(default_factory=list)
    metrics: list[MetricTuple] = field(default_factory=list)
    chunk_scores: dict[str, float] = field(default_factory=dict)
    visited: dict[str, float] = field(default_factory=dict)
    edges: list[dict] = field(default_factory=list)


def hub_penalty(degree: int) -> float:
    return 1.0 / max(1.0, math.log(2 + degree))


def traverse(kg: KG, seeds: list[tuple[str, float]], max_hops: int = 2, max_nodes: int = 60,
             allow_superseded: bool = False, use_metrics: bool = True, metric_filter: str = "") -> TraversalResult:
    res = TraversalResult()
    heap: list[tuple[float, int, str, list[str]]] = []
    counter = 0
    for nid, s in seeds:
        if nid in kg.g:
            heapq.heappush(heap, (-s, counter, nid, [nid]))
            counter += 1
    while heap and len(res.visited) < max_nodes:
        neg, _, nid, path = heapq.heappop(heap)
        score = -neg
        if nid in res.visited:
            continue
        if not allow_superseded and kg.is_superseded(nid) and len(path) > 1:
            continue
        res.visited[nid] = score
        node = kg.node(nid)
        if len(path) > 1:
            res.paths.append(path)
        for cid in node.properties.get("chunk_ids", [])[:6]:
            res.chunk_scores[cid] = max(res.chunk_scores.get(cid, 0.0), score)
        if node.type == "Metric" and use_metrics:
            mt = {k: node.properties.get(k) for k in MetricTuple.model_fields}
            if mt.get("entity") and mt.get("table_id"):
                res.metrics.append(MetricTuple.model_validate({**mt, "page": mt.get("page") or 0}))
        if len(path) - 1 >= max_hops or (node.type in NO_EXPAND and len(path) > 1):
            continue
        edges = [(e, e.dst) for e in kg.out_edges(nid)] + [(e, e.src) for e in kg.in_edges(nid)]
        for e, other in edges:
            if not use_metrics and e.relation == "LIMIT_SET_TO" and e.extractor == "rules:table":
                continue
            w = REL_WEIGHT.get(e.relation, 0.3) * e.confidence
            nxt = score * w * hub_penalty(kg.degree(other))
            if metric_filter and e.relation == "LIMIT_SET_TO":
                name = kg.node(other).canonical_name.lower()
                if metric_filter.lower() not in name:
                    nxt *= 0.5
            if e.chunk_id:
                res.chunk_scores[e.chunk_id] = max(res.chunk_scores.get(e.chunk_id, 0.0), nxt)
            res.edges.append({"src": e.src, "relation": e.relation, "dst": e.dst, "chunk_id": e.chunk_id,
                              "page": e.page, "extractor": e.extractor})
            if other not in res.visited:
                heapq.heappush(heap, (-nxt, counter, other, path + [other]))
                counter += 1
    return res
