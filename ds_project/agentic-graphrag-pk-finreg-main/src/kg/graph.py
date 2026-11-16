"""NetworkX-backed KG with contract-validated nodes and edges, saved as JSON (issue #27)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import networkx as nx

from contracts.models import Edge, Node

ROOT = Path(__file__).resolve().parents[2]
KG_PATH = ROOT / "data" / "kg" / "kg.json"


def slug(text: str, n: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n] or "x"


def short_hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:10]


class KG:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    # -- mutation -------------------------------------------------------------------------
    def add_node(self, node: Node) -> str:
        if node.node_id in self.g:
            data = self.g.nodes[node.node_id]["node"]
            merged = set(data.aliases) | set(node.aliases)
            if node.canonical_name != data.canonical_name:
                merged.add(node.canonical_name)
            merged.discard(data.canonical_name)
            data.aliases = sorted(merged)
            for k, v in node.properties.items():
                if k == "chunk_ids":
                    data.properties[k] = sorted(set(data.properties.get(k, [])) | set(v))
                else:
                    data.properties.setdefault(k, v)
        else:
            self.g.add_node(node.node_id, node=node)
        return node.node_id

    def add_edge(self, edge: Edge) -> None:
        if edge.src not in self.g or edge.dst not in self.g:
            raise KeyError(f"edge endpoints missing: {edge.src} -> {edge.dst}")
        key = f"{edge.relation}|{edge.chunk_id}"
        if self.g.has_edge(edge.src, edge.dst, key):
            old = self.g.edges[edge.src, edge.dst, key]["edge"]
            if edge.confidence <= old.confidence:
                return
        self.g.add_edge(edge.src, edge.dst, key=key, edge=edge)

    # -- access ---------------------------------------------------------------------------
    def node(self, node_id: str) -> Node:
        return self.g.nodes[node_id]["node"]

    def nodes(self, type_: str | None = None) -> Iterable[Node]:
        for _, d in self.g.nodes(data=True):
            if type_ is None or d["node"].type == type_:
                yield d["node"]

    def edges(self) -> Iterable[Edge]:
        for _, _, d in self.g.edges(data=True):
            yield d["edge"]

    def out_edges(self, node_id: str) -> list[Edge]:
        return [d["edge"] for _, _, d in self.g.out_edges(node_id, data=True)]

    def in_edges(self, node_id: str) -> list[Edge]:
        return [d["edge"] for _, _, d in self.g.in_edges(node_id, data=True)]

    def degree(self, node_id: str) -> int:
        return self.g.degree(node_id)

    def is_superseded(self, node_id: str) -> bool:
        n = self.node(node_id)
        doc = n.properties.get("doc_id")
        if n.type == "Regulation":
            return n.properties.get("status") == "superseded"
        if doc and f"doc:{doc}" in self.g:
            return self.node(f"doc:{doc}").properties.get("status") == "superseded"
        return False

    def stats(self) -> dict:
        return {
            "nodes": self.g.number_of_nodes(),
            "edges": self.g.number_of_edges(),
            "node_types": dict(Counter(n.type for n in self.nodes())),
            "relations": dict(Counter(e.relation for e in self.edges())),
            "extractors": dict(Counter(e.extractor.split(":")[0] + ":" + e.extractor.split(":")[1]
                                       if ":" in e.extractor else e.extractor for e in self.edges())),
        }

    # -- io -------------------------------------------------------------------------------
    def save(self, path: Path = KG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [n.model_dump() for n in self.nodes()],
            "edges": [e.model_dump() for e in self.edges()],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = KG_PATH) -> KG:
        kg = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for n in data["nodes"]:
            kg.add_node(Node.model_validate(n))
        for e in data["edges"]:
            kg.add_edge(Edge.model_validate(e))
        kg.from_disk = True
        return kg
