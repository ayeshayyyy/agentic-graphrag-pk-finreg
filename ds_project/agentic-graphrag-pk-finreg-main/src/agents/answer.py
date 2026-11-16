"""Context fusion, synthesis and citation validation (issues #31, #32), shared by every system so
the graph system and the baselines differ only in what they retrieve.

* Fusion: parents of the top child chunks (deduplicated) plus metric lines, packed into a fixed
  token budget. Each block is labelled with its child chunk id, which is what the model cites.
* Synthesis: one prompt for all systems; the model answers with [chunk_id] citations or says
  INSUFFICIENT_CONTEXT (abstain).
* Validation (code, not an LLM): every citation must be a block in the context, and every number in
  the answer must occur in the cited blocks. Failures trigger at most one retry with the errors listed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from contracts.models import Chunk, MetricTuple
from ingest.tokens import count_tokens
from retrieval.index import ChunkStore

CONTEXT_BUDGET = 2400  # tokens of evidence sent to the generator (same for every system)
ABSTAIN = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = f"""You answer questions about Pakistani financial regulation (FBR tax law, SBP/SECP rules, bank schedules of charges) using ONLY the numbered context blocks.
Rules:
- Every sentence that states a fact must end with the id of the block it comes from, in square brackets, e.g. [federal-1b611d31c667-c00042].
- Copy numbers, rates and fees exactly as written in the context.
- If the context does not contain the answer, reply exactly: {ABSTAIN}
- Be concise: at most 5 sentences."""

CITE_RE = re.compile(r"\[([a-z]+-[0-9a-f]{12}-[cp]\d{5})\]")
NUM_RE = re.compile(r"(?<![\w.])(?:rs\.?\s*|us\s?\$\s*|pkr\s*)?\d[\d,]*(?:\.\d+)?\s*%?", re.IGNORECASE)


@dataclass
class Context:
    blocks: list[tuple[str, str]] = field(default_factory=list)  # (cite id, text)
    metrics: list[MetricTuple] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    tokens: int = 0

    def render(self) -> str:
        return "\n\n".join(f"[{cid}]\n{text}" for cid, text in self.blocks)

    def ids(self) -> set[str]:
        return {cid for cid, _ in self.blocks}

    def text_of(self, cid: str) -> str:
        return next((t for c, t in self.blocks if c == cid), "")


def fuse(store: ChunkStore, ranked_chunks: list[tuple[str, float]], metrics: list[MetricTuple] | None = None,
         budget: int = CONTEXT_BUDGET, use_parents: bool = True, max_metrics: int = 25) -> Context:
    ctx = Context()
    used_parents: set[str] = set()
    # metric lines first: they are short, exact and the thing fee questions need
    by_chunk: dict[str, list[MetricTuple]] = {}
    for m in (metrics or [])[:max_metrics]:
        if m.chunk_id:
            by_chunk.setdefault(m.chunk_id, []).append(m)
    for cid, ms in by_chunk.items():
        if cid not in store.by_id:
            continue
        lines = [f"{m.entity} | {m.metric}: {m.value} (period {m.year_or_limit}, page {m.page})" for m in ms]
        text = "Table values:\n" + "\n".join(lines)
        t = count_tokens(text)
        if ctx.tokens + t > budget * 0.35:
            break
        ctx.blocks.append((cid, text))
        ctx.metrics.extend(ms)
        ctx.tokens += t
    for cid, _ in ranked_chunks:
        if cid not in store.by_id:
            continue
        child = store.by_id[cid]
        chunk = store.parent_of(cid) if use_parents else child
        if chunk.chunk_id in used_parents:
            continue
        t = chunk.token_count
        if ctx.tokens + t > budget:
            if child.token_count + ctx.tokens <= budget:  # fall back to the child
                chunk, t = child, child.token_count
            else:
                continue
        used_parents.add(chunk.chunk_id)
        # cite the child id (stable, maps to the exact embedded passage) but show the parent text
        if cid in ctx.ids():
            continue
        ctx.blocks.append((cid, chunk.text))
        ctx.chunks.append(chunk)
        ctx.tokens += t
    return ctx


def build_user_prompt(question: str, ctx: Context) -> str:
    return f"Context:\n{ctx.render()}\n\nQuestion: {question}\nAnswer (with [block id] citations):"


def _norm_num(s: str) -> str:
    s = s.lower().replace("rs.", "").replace("rs", "").replace("us$", "").replace("pkr", "").replace("$", "")
    s = re.sub(r"[\s,]", "", s)
    s = re.sub(r"/-$", "", s)
    return s.rstrip(".")


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(text):
        n = _norm_num(m)
        if n and re.search(r"\d", n):
            out.add(n)
    return out


def validate(answer: str, ctx: Context) -> list[str]:
    """Return a list of problems; empty means the answer passes."""
    if answer.strip().startswith(ABSTAIN):
        return []
    errors = []
    cites = CITE_RE.findall(answer)
    if not cites:
        errors.append("no citations")
    bad = [c for c in cites if c not in ctx.ids()]
    if bad:
        errors.append(f"citations not in context: {', '.join(sorted(set(bad)))}")
    cited_text = " ".join(ctx.text_of(c) for c in cites if c in ctx.ids())
    allowed = numbers_in(cited_text) | {n for n in numbers_in(ctx.render()) if len(n) <= 1}
    stripped = CITE_RE.sub("", answer)
    missing = [n for n in numbers_in(stripped) if n not in allowed and not re.fullmatch(r"\d", n)]
    if missing:
        errors.append(f"numbers not found in the cited blocks: {', '.join(sorted(missing)[:8])}")
    return errors


def synthesize(llm, question: str, ctx: Context, max_retries: int = 1, max_new_tokens: int = 300):
    """Return (answer_text, citations, abstained, trace_steps)."""
    trace = []
    if not ctx.blocks:
        return ABSTAIN, [], True, [{"step": "synthesize", "note": "empty context"}]
    user = build_user_prompt(question, ctx)
    answer = llm.generate(SYSTEM_PROMPT, user, max_new_tokens=max_new_tokens).strip()
    errors = validate(answer, ctx)
    trace.append({"step": "synthesize", "attempt": 0, "errors": errors})
    attempt = 0
    while errors and attempt < max_retries:
        attempt += 1
        fix = (f"{user}\n\nYour previous answer had problems: {'; '.join(errors)}.\n"
               f"Rewrite it using only the context, citing block ids exactly, or reply {ABSTAIN}.")
        answer = llm.generate(SYSTEM_PROMPT, fix, max_new_tokens=max_new_tokens).strip()
        errors = validate(answer, ctx)
        trace.append({"step": "synthesize", "attempt": attempt, "errors": errors})
    abstained = answer.startswith(ABSTAIN)
    if errors and not abstained:
        # keep the answer but drop citations that point outside the context
        trace.append({"step": "validate", "unresolved": errors})
    cites = [c for c in dict.fromkeys(CITE_RE.findall(answer)) if c in ctx.ids()]
    return answer, cites, abstained, trace
