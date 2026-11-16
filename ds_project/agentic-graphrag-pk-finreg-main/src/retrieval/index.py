"""Retrieval over child chunks (embedded) with parent lookup (sent to the LLM).

    python -m retrieval.index build      # embeds children with bge-small (CPU is fine), writes data/index/

Dense: bge-small-en-v1.5, normalised, FAISS inner product (= cosine). Queries get the bge
query instruction prefix. Sparse: BM25Okapi on lower-cased word tokens. Hybrid: reciprocal
rank fusion (k=60).
"""

from __future__ import annotations

import argparse
import json
import re
from functools import cached_property
from pathlib import Path

import numpy as np

from contracts.models import Chunk

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"
EMBEDDER = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class ChunkStore:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.children = [c for c in chunks if c.parent_id]
        self.child_ids = [c.chunk_id for c in self.children]

    @classmethod
    def load(cls, path: Path = CHUNKS) -> ChunkStore:
        with open(path, encoding="utf-8") as f:
            return cls([Chunk.model_validate_json(line) for line in f if line.strip()])

    def parent_of(self, chunk_id: str) -> Chunk:
        c = self.by_id[chunk_id]
        return self.by_id[c.parent_id] if c.parent_id else c


class Embedder:
    def __init__(self, model: str = EMBEDDER, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)

    def docs(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 500, convert_to_numpy=True).astype("float32")

    def query(self, text: str) -> np.ndarray:
        return self.docs([QUERY_PREFIX + text])[0]


class Retriever:
    """Dense, BM25 and hybrid search over child chunks."""

    def __init__(self, store: ChunkStore, vectors: np.ndarray | None = None, embedder: Embedder | None = None):
        self.store = store
        self._vectors = vectors
        self._embedder = embedder

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, chunks: Path = CHUNKS) -> Retriever:
        store = ChunkStore.load(chunks)
        vec_path = index_dir / "child_vectors.npy"
        ids_path = index_dir / "child_ids.json"
        vectors = None
        if vec_path.exists():
            ids = json.loads(ids_path.read_text())
            if ids != store.child_ids:
                raise RuntimeError("index is stale: rerun `python -m retrieval.index build`")
            vectors = np.load(vec_path)
        return cls(store, vectors)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @cached_property
    def faiss(self):
        import faiss

        if self._vectors is None:
            self._vectors = self.embedder.docs([c.text for c in self.store.children])
        idx = faiss.IndexFlatIP(self._vectors.shape[1])
        idx.add(self._vectors)
        return idx

    @cached_property
    def bm25(self):
        from rank_bm25 import BM25Okapi

        return BM25Okapi([tokenize(c.text) for c in self.store.children])

    @cached_property
    def _row(self) -> dict[str, int]:
        return {cid: i for i, cid in enumerate(self.store.child_ids)}

    def score_chunks(self, query: str, chunk_ids: list[str]) -> dict[str, float]:
        """Cosine similarity of the query to specific child chunks (for re-ranking graph evidence)."""
        _ = self.faiss  # ensures vectors exist
        q = self.embedder.query(query)
        rows = [(cid, self._row[cid]) for cid in chunk_ids if cid in self._row]
        if not rows:
            return {}
        sims = self._vectors[[r for _, r in rows]] @ q
        return {cid: float(s) for (cid, _), s in zip(rows, sims)}

    def dense(self, query: str, k: int = 10, doc_filter: set[str] | None = None) -> list[tuple[str, float]]:
        q = self.embedder.query(query)[None, :]
        n = k if not doc_filter else min(len(self.store.children), k * 20)
        scores, idx = self.faiss.search(q, n)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            c = self.store.children[i]
            if doc_filter and c.doc_id not in doc_filter:
                continue
            out.append((c.chunk_id, float(s)))
            if len(out) >= k:
                break
        return out

    def sparse(self, query: str, k: int = 10, doc_filter: set[str] | None = None) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            c = self.store.children[i]
            if doc_filter and c.doc_id not in doc_filter:
                continue
            out.append((c.chunk_id, float(scores[i])))
            if len(out) >= k:
                break
        return out

    def hybrid(self, query: str, k: int = 10, doc_filter: set[str] | None = None, rrf_k: int = 60):
        fused: dict[str, float] = {}
        for ranking in (self.dense(query, k * 3, doc_filter), self.sparse(query, k * 3, doc_filter)):
            for rank, (cid, _) in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


def build(chunks: Path = CHUNKS, out: Path = INDEX_DIR) -> None:
    store = ChunkStore.load(chunks)
    vecs = Embedder().docs([c.text for c in store.children])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "child_vectors.npy", vecs)
    (out / "child_ids.json").write_text(json.dumps(store.child_ids))
    print(f"embedded {len(store.children)} child chunks -> {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args(argv)
    build()


if __name__ == "__main__":
    main()
