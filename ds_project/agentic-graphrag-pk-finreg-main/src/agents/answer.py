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

CONTEXT_BUDGET = 1500  # tokens of evidence sent to the generator (same for every system)
MAX_BLOCKS = 6  # a 1.5B model reads a few blocks far better than many
ABSTAIN = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = f"""You answer questions about Pakistani financial regulation (FBR tax law, SBP/SECP rules, bank schedules of charges) using ONLY the numbered context blocks.
Rules:
- Write 1-4 sentences. End every sentence with the number of the block it comes from, e.g. "The fee is Rs. 500/- per cheque [2]."
- Copy numbers, rates and fees exactly as written in the context.
- Only if no block answers the question, reply exactly: {ABSTAIN}"""

# Small models can't reliably copy long chunk ids, so the prompt labels blocks [1], [2], ...; answers are
# validated on those labels and stored with the labels replaced by chunk ids (CITE_RE matches those).
GROUNDING_MIN = 0.6
GROUNDING_STOP = frozenset(["this", "that", "these", "those", "with", "from", "which", "where", "when", "what", "will", "shall", "must", "also", "have", "been", "there", "their", "they", "them", "than", "then", "into", "upon", "such", "each", "other", "only", "under", "above", "below", "about", "would", "could", "should", "does", "according", "states", "stated", "provides", "provided", "block", "blocks", "context"])
CITE_RE = re.compile(r"\[([a-z]+-[0-9a-f]{12}-[cp]\d{5})\]")
LABEL_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
NUM_RE = re.compile(r"(?<![\w.])(?:rs\.?\s*|us\s?\$\s*|pkr\s*)?\d[\d,]*(?:\.\d+)?\s*%?", re.IGNORECASE)


@dataclass
class Context:
    blocks: list[tuple[str, str]] = field(default_factory=list)  # (cite id, text)
    metrics: list[MetricTuple] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    tokens: int = 0

    def render(self) -> str:
        return "\n\n".join(f"[{i}]\n{text}" for i, (_, text) in enumerate(self.blocks, 1))

    def label_to_id(self, label: str) -> str | None:
        i = int(label)
        return self.blocks[i - 1][0] if 1 <= i <= len(self.blocks) else None

    def to_ids(self, answer: str) -> str:
        """Replace [2] / [1, 3] labels with [chunk_id] citations."""
        def sub(m):
            ids = [self.label_to_id(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
            return "".join(f"[{c}]" for c in ids if c) or m.group(0)
        return LABEL_RE.sub(sub, answer)

    def ids(self) -> set[str]:
        return {cid for cid, _ in self.blocks}

    def text_of(self, cid: str) -> str:
        return next((t for c, t in self.blocks if c == cid), "")


def fuse(store: ChunkStore, ranked_chunks: list[tuple[str, float]], metrics: list[MetricTuple] | None = None,
         budget: int = CONTEXT_BUDGET, use_parents: bool = True, max_metrics: int = 25,
         max_blocks: int = MAX_BLOCKS) -> Context:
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
        if len(ctx.blocks) >= max_blocks:
            break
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
    return (f"Question: {question}\n\nContext blocks:\n{ctx.render()}\n\nQuestion: {question}\n"
            "Answer the question in full sentence(s) using facts from the blocks above. Put the block "
            "number in square brackets at the end of each sentence.\nAnswer:")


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


def validate(answer: str, ctx: Context, question: str = "") -> list[str]:
    """Return a list of problems; empty means the answer passes."""
    if ABSTAIN in answer[:60]:
        return []
    errors = []
    cites = CITE_RE.findall(answer)
    if LABEL_RE.search(answer):
        errors.append(f"block numbers not in the context: {', '.join(LABEL_RE.findall(answer))}")
    if not cites:
        errors.append("no citations")
    elif len(re.findall(r"[A-Za-z]{2,}", CITE_RE.sub("", answer))) < 2:
        errors.append("no answer text, only citations")
    bad = [c for c in cites if c not in ctx.ids()]
    if bad:
        errors.append(f"citations not in context: {', '.join(sorted(set(bad)))}")
    cited_text = " ".join(ctx.text_of(c) for c in cites if c in ctx.ids())
    if not cited_text:
        return errors  # nothing to check numbers/grounding against: the citation problem is the error
    # numbers may come from the cited blocks or from the question itself ("section 149", "2025")
    allowed = numbers_in(cited_text) | numbers_in(question)
    stripped = CITE_RE.sub("", answer)
    missing = [n for n in numbers_in(stripped) if n not in allowed and not re.fullmatch(r"\d", n)]
    if missing:
        errors.append(f"numbers not found in the cited blocks: {', '.join(sorted(missing)[:8])}")
    # grounding: most content words must come from the cited blocks or the question
    words = [w for w in re.findall(r"[a-z]{4,}", stripped.lower()) if w not in GROUNDING_STOP]
    if cites and words:
        source = set(re.findall(r"[a-z]{4,}", (cited_text + " " + question).lower()))
        share = sum(w in source for w in words) / len(words)
        if share < GROUNDING_MIN:
            errors.append(f"answer not supported by the cited blocks ({share:.0%} of its words found there)")
    return errors


CITATION_ONLY_ERRORS = ("no citations", "block numbers not in the context", "citations not in context")


def _clean(raw: str) -> str:
    return re.sub(r"\*\*|__", "", raw).strip()


def _only_citation_problems(errors: list[str]) -> bool:
    return bool(errors) and all(e.startswith(CITATION_ONLY_ERRORS) for e in errors)


def attribute(answer: str, ctx: Context, question: str = "") -> str:
    """Post-hoc attribution: cite, for each uncited sentence, the block that best contains its numbers and words.

    Deterministic code, used only when the model's answer is otherwise valid but uncited; the result still has
    to pass ``validate`` (numbers and grounding are checked against the chosen block)."""
    answer = LABEL_RE.sub("", answer)  # drop labels that point outside the context
    # sentence ends, but not after abbreviations like "Rs." / "No." / "s."
    sentences = re.split(r"(?<!Rs\.)(?<!rs\.)(?<!No\.)(?<!\bs\.)(?<=[.!?])\s+(?=[A-Z(])", answer.strip())
    q_words = set(re.findall(r"[a-z]{4,}", question.lower()))
    out = []
    for s in sentences:
        if CITE_RE.search(s) or len(re.findall(r"[A-Za-z]{2,}", s)) < 2:
            out.append(s)
            continue
        nums = numbers_in(s)
        words = {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in GROUNDING_STOP} - q_words
        best, best_score = None, 0.0
        for cid, text in ctx.blocks:
            low = text.lower()
            score = 2.0 * len(nums & numbers_in(text)) + sum(w in low for w in words) / max(1, len(words))
            if score > best_score:
                best, best_score = cid, score
        if best is None:
            out.append(s)
            continue
        m = re.match(r"^(.*?)([.!?]?)$", s, re.DOTALL)
        out.append(f"{m.group(1).rstrip()} [{best}]{m.group(2)}")
    return " ".join(out)


def synthesize(llm, question: str, ctx: Context, max_retries: int = 1, max_new_tokens: int = 300):
    """Return (answer_text, citations, abstained, trace_steps).

    One LLM retry at most. If the only problem is missing/wrong citations, the retry asks the model to add block
    numbers to its own answer (not to rewrite it); if that still fails, code attributes the citations
    (``attribute``), recorded in the trace as an ``attribute`` step so metrics can report it separately."""
    trace = []
    if not ctx.blocks:
        return ABSTAIN, [], True, [{"step": "synthesize", "note": "empty context"}]
    user = build_user_prompt(question, ctx)
    raw = _clean(llm.generate(SYSTEM_PROMPT, user, max_new_tokens=max_new_tokens))
    answer = ctx.to_ids(raw)
    errors = validate(answer, ctx, question)
    trace.append({"step": "synthesize", "attempt": 0, "errors": errors, "raw": raw[:400]})
    first_answer, first_errors = answer, errors
    attempt = 0
    while errors and attempt < max_retries:
        attempt += 1
        if _only_citation_problems(errors):
            fix = (f"{user}\n\nYour answer was:\n{LABEL_RE.sub('', CITE_RE.sub('', raw)).strip()}\n\n"
                   "Repeat this answer word for word, adding the number of the supporting block in square "
                   "brackets at the end of each sentence.")
        else:
            fix = (f"{user}\n\nYour previous answer had problems: {'; '.join(errors)}.\n"
                   f"Rewrite it using only the context, ending each sentence with a block number like [1], "
                   f"or reply {ABSTAIN}.")
        raw = _clean(llm.generate(SYSTEM_PROMPT, fix, max_new_tokens=max_new_tokens))
        answer = ctx.to_ids(raw)
        errors = validate(answer, ctx, question)
        trace.append({"step": "synthesize", "attempt": attempt, "errors": errors, "raw": raw[:400]})
    retry_abstained = attempt > 0 and ABSTAIN in answer[:60]
    if errors or (retry_abstained and _only_citation_problems(first_errors)):
        # code fallback: cite an otherwise valid answer (the retry's, else the first one); a retry that
        # gives up must not override a first answer whose only problem was the missing citation
        for cand, cand_errors in ((answer, errors), (first_answer, first_errors)):
            if ABSTAIN in cand[:60] or not _only_citation_problems(cand_errors):
                continue
            cited = attribute(cand, ctx, question)
            cited_errors = validate(cited, ctx, question)
            trace.append({"step": "attribute", "errors": cited_errors})
            if not cited_errors:
                answer, errors = cited, []
                break
    abstained = ABSTAIN in answer[:60]
    if abstained:
        answer = ABSTAIN
    if errors and not abstained:
        trace.append({"step": "validate", "unresolved": errors})
    cites = [c for c in dict.fromkeys(CITE_RE.findall(answer)) if c in ctx.ids()]
    return answer, cites, abstained, trace
