"""Parent/child chunking (issue #17).

* **Children** (embedded): at most ``CHILD_MAX`` tokens with the bge-small tokenizer, so they fit
  the embedder's 512-token window together with the header line.
* **Parents** (sent to the LLM): consecutive units of the same section/item, packed up to
  ``PARENT_MAX`` tokens (target 600-800). A single unit longer than that is split on clause,
  then line, then word boundaries.

Every chunk text starts with a header line ``<doc title> | <section path>`` so a chunk read on
its own still says where it comes from.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from contracts.models import Chunk

from .structure import CLAUSE_RE, SUBSECTION_RE, Unit
from .tokens import count_tokens

CHILD_MAX = 450
PARENT_MAX = 800


def _group_key(u: Unit) -> tuple:
    """Units that may share a parent: same section (statutes) or same item (banks)."""
    if u.family == "bank":
        return (u.doc_id, tuple(u.path[:3]))
    path = [p for p in u.path if p != "footnotes"]
    if path and re.match(r"^\(\w+\)$", path[-1]):
        path = path[:-1]
    return (u.doc_id, tuple(path), u.kind == "footnote")


def _split_text(text: str, budget: int) -> list[str]:
    """Split ``text`` into pieces of at most ``budget`` tokens on the best boundary available."""
    if count_tokens(text) <= budget:
        return [text]
    lines = text.split("\n")
    # boundaries: sub-section/clause starts first, then any line
    starts = [i for i, ln in enumerate(lines) if i and (SUBSECTION_RE.match(ln) or CLAUSE_RE.match(ln))]
    blocks: list[str] = []
    if starts:
        prev = 0
        for s in starts + [len(lines)]:
            blocks.append("\n".join(lines[prev:s]))
            prev = s
    else:
        blocks = lines
    out: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for b in blocks:
        bt = count_tokens(b)
        if bt > budget:
            if cur:
                out.append("\n".join(cur))
                cur, cur_tok = [], 0
            if starts and "\n" in b:
                out.extend(_split_text_lines(b, budget))
            else:
                out.extend(_split_words(b, budget))
            continue
        if cur and cur_tok + bt + 1 > budget:
            out.append("\n".join(cur))
            cur, cur_tok = [], 0
        cur.append(b)
        cur_tok += bt + 1
    if cur:
        out.append("\n".join(cur))
    return [o for o in out if o.strip()]


def _split_text_lines(text: str, budget: int) -> list[str]:
    out, cur, cur_tok = [], [], 0
    for ln in text.split("\n"):
        t = count_tokens(ln)
        if t > budget:
            if cur:
                out.append("\n".join(cur))
                cur, cur_tok = [], 0
            out.extend(_split_words(ln, budget))
            continue
        if cur and cur_tok + t + 1 > budget:
            out.append("\n".join(cur))
            cur, cur_tok = [], 0
        cur.append(ln)
        cur_tok += t + 1
    if cur:
        out.append("\n".join(cur))
    return out


def _split_words(text: str, budget: int) -> list[str]:
    """Greedy word packing; each piece is checked with the real tokenizer."""
    words, out, start = text.split(), [], 0
    while start < len(words):
        lo, hi = start + 1, len(words)
        # binary search the longest prefix that fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(" ".join(words[start:mid])) <= budget:
                lo = mid
            else:
                hi = mid - 1
        out.append(" ".join(words[start:lo]))
        start = lo
    return out


def _header(title: str, path: list[str]) -> str:
    return f"{title} | {' > '.join(path)}"


def build_chunks(units: Iterable[Unit], titles: dict[str, str]) -> tuple[list[Chunk], dict[str, str]]:
    """Return (chunks, unit_id -> child chunk id). Parents have ``parent_id=None``."""
    chunks: list[Chunk] = []
    unit_to_child: dict[str, str] = {}
    groups: list[list[Unit]] = []
    last_key = None
    for u in units:
        k = _group_key(u)
        if k != last_key:
            groups.append([])
            last_key = k
        groups[-1].append(u)

    counters: dict[str, int] = {}

    def new_id(doc_id: str, kind: str) -> str:
        n = counters.get(doc_id + kind, 0)
        counters[doc_id + kind] = n + 1
        return f"{doc_id}-{kind}{n:05d}"

    for g in groups:
        doc_id = g[0].doc_id
        title = titles.get(doc_id, doc_id)
        sec_path = list(_group_key(g[0])[1]) or g[0].path
        header = _header(title, sec_path)
        head_tok = count_tokens(header) + 1
        # pack units into parents
        parents: list[list[tuple[Unit, str]]] = [[]]
        ptok = head_tok
        for u in g:
            for piece in _split_text(u.text, PARENT_MAX - head_tok):
                t = count_tokens(piece) + 1
                if parents[-1] and ptok + t > PARENT_MAX:
                    parents.append([])
                    ptok = head_tok
                parents[-1].append((u, piece))
                ptok += t
        for plist in parents:
            if not plist:
                continue
            pid = new_id(doc_id, "p")
            ptext = header + "\n" + "\n".join(piece for _, piece in plist)
            pages = sorted({p for u, _ in plist for p in u.pages})
            chunks.append(Chunk(chunk_id=pid, parent_id=None, doc_id=doc_id, section=" > ".join(sec_path),
                                pages=pages, text=ptext, token_count=count_tokens(ptext)))
            # children: pack pieces (re-split to CHILD budget) keeping unit boundaries
            cur: list[tuple[Unit, str]] = []
            ctok = 0

            def emit(cur, pid=pid, doc_id=doc_id, title=title, sec_path=sec_path):
                if not cur:
                    return
                us = [u for u, _ in cur]
                path = us[0].path if len({tuple(u.path) for u in us}) == 1 else sec_path
                h = _header(title, path)
                text = h + "\n" + "\n".join(p for _, p in cur)
                cid = new_id(doc_id, "c")
                chunks.append(Chunk(chunk_id=cid, parent_id=pid, doc_id=doc_id, section=" > ".join(path),
                                    pages=sorted({p for u in us for p in u.pages}), text=text,
                                    token_count=count_tokens(text)))
                for u in us:
                    unit_to_child.setdefault(u.unit_id, cid)

            for u, piece in plist:
                hdr_t = count_tokens(_header(title, u.path)) + 1
                for sub in _split_text(piece, CHILD_MAX - max(hdr_t, head_tok) - 2):
                    t = count_tokens(sub) + 1
                    if cur and ctok + t > CHILD_MAX:
                        emit(cur)
                        cur, ctok = [], max(hdr_t, head_tok)
                    if not cur:
                        ctok = max(hdr_t, head_tok)
                    cur.append((u, sub))
                    ctok += t
            emit(cur)
    return chunks, unit_to_child
