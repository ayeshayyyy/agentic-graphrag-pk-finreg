# Agentic GraphRAG for Multi-hop Compliance QA over Pakistani Financial Regulation on Free GPUs (draft)

Status: dataset and method sections drafted from the code (#52); results sections are placeholders that must
be filled only from `RunRecord`s (`data/runs/*/run.json`). Every number below cites its source file.

## 1 Introduction (to write, #52)

- Problem: compliance questions in Pakistan span tax law (FBR), banking regulation (SBP), securities law (SECP)
  and bank product terms, and often need several provisions or documents (an amendment plus the amended
  section; a fee in two schedule periods).
- Constraint: free T4 GPUs, 1-3B open generators, no paid APIs.
- Claim to test (not assume): a structure-aware KG plus agentic routing beats a well-built chunk RAG baseline
  at equal context budget on multi-hop questions. A careful negative result is reportable.

## 2 Related work (#50, #51) — references must be verified before writing

To cover, each with a verified citation: Microsoft GraphRAG; LightRAG; HippoRAG; dense passage retrieval and
BM25 hybrids; LangGraph-style agent flows; constrained decoding (Outlines); faithfulness evaluation with LLM
judges and NLI; legal/regulatory QA benchmarks. Keep a search log in `paper/novelty_log.md` (#51). Soften any
"first" claim unless the log supports it (#71). Remove citation debris from the proposal (#69); verify every
named system exists as described (#70).

## 3 Corpus and benchmark

**Corpus snapshot (2026-11-09).** 26 public PDFs, 2,992 pages: the Income Tax Ordinance 2001 and Income Tax
Rules 2002 (consolidated to 2026), Finance Acts 2024-2026, 20 HBL schedules of bank charges (conventional and
Islamic, 2025-H1 to 2026-H2, with addenda) and the Meezan Bank schedule for 2026-H1 (`data/raw/manifest.csv`).
1,165 pages are scans (Gazette Finance Acts, parts of the Rules) and were OCR'd with Tesseract 5; 602 OCR pages
with word validity < 0.6 are excluded (`reports/phase1_findings.md`). SBP and SECP documents (#7, #8) are
[pending; update this paragraph when they are in].

**Parsing.** Statutes are split into schedule / chapter / part > section > sub-section; footnotes of the
consolidated texts are kept as amendment-history units; amending acts are parsed with monotonic section
numbering so quoted sections of the amended law are not taken as the act's own. Bank schedules are parsed from
PDF tables, carrying the heading path across rows and pages and attaching the column header to every value.
Output: [N] units, [N] parent and [N] child chunks, [N] table values (`reports/parse_report.json`).
Measured accuracy: section labels correct on [x/10] sampled pages per family; [x]% of table values occur
verbatim on their PDF page (`reports/parse_accuracy.md`, `reports/metric_exactness.json`).

**Chunks.** Child chunks of at most 450 bge-small tokens are embedded (the embedder's limit is 512); parents of
at most 800 tokens are sent to the generator. Every chunk starts with a `document | section path` header.

**Benchmark.** [N] questions written from the source PDFs by authors without KG access (#62), [~10]%
unanswerable, each with key facts and verbatim evidence quotes checked against the source text; second
reviewer on every item, Cohen's kappa [k] (#39); 30/70 dev/test split stratified by type, hops and
answerability; the test split was locked (sha256 in `data/qa/test.sha256`) and run only after the M4 tag.

## 4 Method

**KG.** Ontology in `docs/ontology.md`: Regulator, Regulation (one per document, with status), Provision,
Product, Metric, Entity, Condition, RequiredDocument; relations PART_OF, GOVERNED_BY, APPLIES_TO, REQUIRES_DOC,
CONDITIONED_ON, EXCEPTED_IF, LIMIT_SET_TO, AMENDS (with effective date), SUPERSEDES. Every edge carries
provenance (child chunk, section, page, extractor, confidence). Built in two passes: (1) rules — structure,
table values, amendments from footnotes and from Finance Act text, schedule periods; (2) a 1.5-3B model with
constrained JSON extracting APPLIES_TO / REQUIRES_DOC / CONDITIONED_ON / EXCEPTED_IF / LIMIT_SET_TO facts per
chunk, where each fact must quote evidence found in the chunk. Model and prompting chosen by a bake-off on 30
hand-annotated chunks (#25): [result]. Canonicalisation: alias dictionary, then embedding-similarity merge
proposals, the top 100 entities reviewed by hand (#26). KG size: [nodes/edges] (`reports/kg_stats.json`).

**Agentic flow** (LangGraph, `src/agents/flow.py`). Query parsing and entity linking use rules, an alias
dictionary and embedding similarity over node names (no LLM call). Traversal: best-first, 2 hops, edge-type
weights, a hub penalty 1/log(2+degree), superseded schedules skipped unless the question names a period;
graph evidence is re-ranked by query similarity. A coverage check (query-term coverage, intent-specific
evidence for fee / amendment / document questions, named sections present) routes to a hybrid vector fallback
when gaps remain. Fusion packs metric lines and parent chunks into a fixed 2,400-token budget. Synthesis uses
one prompt for all systems with mandatory block-id citations and an explicit abstain token. A code validator
rejects citations outside the context and numbers absent from the cited blocks; one retry at most.

**Baselines.** A0 dense FAISS over the same child chunks; A1 BM25 + dense with reciprocal rank fusion. Same
generator, budget, prompt, validator and `Answer` contract.

## 5 Evaluation

Metrics (`src/evaluation/metrics.py`): key-fact recall and all-facts accuracy (#65), evidence recall computed
from the context of every system (#64), citation support and validity, abstention on unanswerable items,
latency. Faithfulness: claim-level judge with Granite 3.1 8B (different family from the Qwen generator) and an
NLI cross-check, calibrated against human ratings (#66, #43). Statistics: paired bootstrap 95% CIs and exact
McNemar tests (`src/evaluation/stats.py`). Human evaluation: [50-100] test questions, [2-3] blind raters (#46).

## 6 Results — fill only from RunRecords

| System | kf_all | key-fact recall | evidence recall | faithfulness | hallucination | p50 latency |
|---|---|---|---|---|---|---|
| A0 dense | | | | | | |
| A1 hybrid | | | | | | |
| A4 full | | | | | | |

Ablations A2, A3, A5, A6, A7: [table]. Breakdown by question type and hops: [table]. Error analysis by
failure mode (`evaluation.stats.failure_mode`): [table].

## 7 Limitations (to write, #54)

Single snapshot; FBR and two banks dominate; OCR noise on scanned Gazettes; the 8B judge is an exception to
the 1-3B budget; [licence constraints on releasing text, #53]; describe the agent design as what it is: a
rule-routed graph with an LLM only for extraction and synthesis (#72).
