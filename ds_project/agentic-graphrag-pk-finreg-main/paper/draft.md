# Agentic GraphRAG for Multi-hop Compliance QA over Pakistani Financial Regulation on Free GPUs

Status: Sections 1, 3, 4 (rule KG & architecture), 5, and 7 are drafted from verified repository artifacts; Section 2 (related work citations) requires final reference verification, and Section 6 (Results) contains placeholders that must be filled only from Kaggle GPU `RunRecord`s (`data/runs/*/run.json`). Every number below cites its source file.

## 1 Introduction

Financial and tax compliance in Pakistan spans multiple regulators and document types: federal tax statutes and annual Finance Acts (Federal Board of Revenue, FBR), prudential regulations and circulars (State Bank of Pakistan, SBP), corporate and dividend rules (Securities and Exchange Commission of Pakistan, SECP), and commercial bank Schedules of Bank Charges (HBL and Meezan Bank). Answering realistic compliance questions frequently requires multi-hop reasoning across provisions or documents—for example, resolving an amending Finance Act against the consolidated Income Tax Ordinance, comparing fee schedules across semi-annual periods or banks, or checking whether an exception in a circular overrides a general rule.

At the same time, deploying large proprietary APIs or multi-GPU clusters is often impractical for local compliance teams and academic reproducibility. We therefore target a strict compute budget: free T4 GPUs (16 GB VRAM) running 1–3B open-weight generators with no paid APIs.

Rather than assuming that a knowledge graph (KG) automatically helps, we formulate a falsifiable hypothesis: a structure-aware regulatory KG combined with rule-routed agentic traversal outperforms a strong chunk-level RAG baseline (dense and BM25+dense hybrid) at an equal 2,400-token context budget on multi-hop compliance questions, while maintaining strict citation grounding and abstention on unanswerable queries.

## 2 Related work (#50, #51) — references must be verified before writing

To cover, each with a verified citation: Microsoft GraphRAG; LightRAG; HippoRAG; dense passage retrieval and BM25 hybrids; LangGraph-style agent flows; constrained decoding (Outlines); faithfulness evaluation with LLM judges and NLI; legal/regulatory QA benchmarks. Keep a search log in `paper/novelty_log.md` (#51). Soften any "first" claim unless the log supports it (#71). Remove citation debris from the proposal (#69); verify every named system exists as described (#70).

## 3 Corpus and benchmark

**Corpus snapshot.** The expanded corpus comprises **42 public PDFs** totaling **3,512 pages** (`data/raw/manifest.csv`, `data/processed/documents.csv`, `reports/phase1_findings.md`):
- **FBR (5 documents, 2,674 pages, 2,077 usable pages, 997,944 tokens):** *Income Tax Ordinance, 2001* (consolidated to 30.06.2026), *Income Tax Rules, 2002* (consolidated to 15.09.2026), and *Finance Acts 2024–2026*.
- **Banks (21 documents, 318 pages, 318 usable pages, 272,944 tokens):** 20 HBL conventional and Islamic Schedules of Bank Charges (`2025-H1` to `2026-H2`, including addenda) and 1 Meezan Bank schedule (`2026-H1`).
- **SBP (14 documents, 223 pages, 222 usable pages, 102,334 tokens):** Prudential Regulations for SME Financing (2025 and 2026 editions), Consumer Financing, Corporate/Commercial Banking, AML/CFT/CPF Regulations, the Business Conduct & Fair Treatment of Consumers (FTC) framework, and amending/context circulars, manually acquired on 2026-11-17 (`docs/data_sources.md`).
- **SECP (2 documents, 297 pages, 296 usable pages, 115,165 tokens):** *Companies (Distribution of Dividends) Regulations, 2017* (amended to 24.11.2020) and *Companies Regulations, 2024* (updated to 25.07.2025), manually acquired on 2026-11-17 (`docs/data_sources.md`). Because SECP's `robots.txt` specifies `ai-train=no`, SECP text is used strictly for retrieval and never for model fine-tuning.

Across the 3,512 pages, 1,175 scanned pages were OCR'd with Tesseract 5 at 300 dpi (`reports/phase1_findings.md`, `README.md`), and 599 low-quality OCR pages (primarily e-filing form screenshots in *Income Tax Rules, 2002* with word validity `< 0.6`) were excluded, leaving **2,913 usable pages** and **1,488,387** cleaned tokens (`cl100k`).

**Parsing and chunking.** Statutes are parsed hierarchically into schedule / chapter / part > section > sub-section, preserving consolidated footnotes as amendment-history units and enforcing monotonic section numbering in amending acts so quoted sections are not misattributed (`src/ingest/parse.py`). Bank schedules are parsed from PDF tables, propagating heading paths across rows and pages and attaching column headers to every extracted value. Across all 42 documents, parsing produces **15,453 units**, **5,388 parent chunks** (at most 800 tokens, sent to the generator), **7,382 child chunks** (at most 450 `BAAI/bge-small-en-v1.5` tokens, fitting within the 512-token embedder window), and **11,182 `MetricTuple` values** (`reports/parse_report.json`). Every child and parent chunk begins with a `document | section path` header. On a manual audit of 40 sampled pages (10 per document family), section labels were accurate on **39/40 (97.5%)** pages (`reports/parse_accuracy.md`), and **11,182/11,182 (100%)** extracted table values occur verbatim on their source PDF page (`reports/metric_exactness.json`).

**QA benchmark.** We constructed a **420-item** benchmark (`data/qa/authored.csv`, `data/qa/all.jsonl`) following `docs/qa_annotation_guide.md`, with **43 unanswerable items (10.2%)** (`22` out-of-corpus, `21` not-stated) and **377 answerable items**: `cross_document` (78, 18.6%), `provision_lookup` (66, 15.7%), `amendment` (62, 14.8%), `fee_lookup` (53, 12.6%), `exception` (41, 9.8%), `temporal_comparison` (30, 7.1%), `required_documents` (27, 6.4%), and `definition` (20, 4.8%). Among answerable items, **44.6%** are multi-hop (`209` 1-hop, `137` 2-hop, `31` 3-hop), spanning FBR (`197` spans), SBP (`152`), HBL (`111`), SECP (`65`), and Meezan Bank (`53`). Every answerable item includes `key_facts` and verbatim `quote` + `page` spans verified with **0 strict substring misses** against `data/processed/pages.jsonl`. Model-assisted double-annotation review (`data/qa/review_a.csv`, `data/qa/review_b.csv`) yielded Cohen's $\kappa = 0.856$ on acceptance and $\kappa = 0.9539$ on question type (`scripts/qa_tools.py kappa`). The dataset is split 30/70 into **125 `dev`** and **295 `test`** items stratified by `type`, `hops` (capped at 3), and `answerable`, with the test split locked via SHA-256 (`data/qa/test.sha256`).

## 4 Method

**Knowledge graph.** Following `docs/ontology.md`, the KG models `Regulator`, `Regulation` (one per document, with status), `Provision`, `Product`, `Metric`, `Entity`, `Condition`, and `RequiredDocument`, connected by `PART_OF`, `GOVERNED_BY`, `APPLIES_TO`, `REQUIRES_DOC`, `CONDITIONED_ON`, `EXCEPTED_IF`, `LIMIT_SET_TO`, `AMENDS` (with effective date), and `SUPERSEDES`. Every edge stores provenance (child chunk ID, section, page, extractor, and confidence). The KG is built in two passes:
1. **Rule-based pass (`src/kg/build.py`):** extracts structural hierarchy, table metrics, footnote/Finance Act/circular amendments, and schedule period supersession. The current rule-based KG contains **13,907 nodes** and **15,828 edges** (`3` Regulators, `42` Regulations, `1,779` Provisions, `1,462` Products, `10,619` Metrics, `2` Entities; `0` edges without chunk provenance; `reports/kg_stats.json`).
2. **GPU LLM extraction pass (`[PENDING: Kaggle GPU bake-off and merge]`):** a 1.5–3B model with constrained JSON decoding extracts `APPLIES_TO`, `REQUIRES_DOC`, `CONDITIONED_ON`, `EXCEPTED_IF`, and `LIMIT_SET_TO` relations per chunk with verbatim chunk-level evidence, followed by alias and embedding-similarity entity canonicalisation (`[nodes/edges after merge]`).

**Agentic flow (`src/agents/flow.py`).** Query parsing and entity linking use deterministic rules, an alias dictionary, and embedding similarity over node names (no LLM call). Graph traversal runs best-first search up to 2 hops with edge-type weights and a $1/\log(2 + \text{degree})$ hub penalty, skipping superseded schedules unless the query specifies a period, then re-ranks graph evidence by query similarity. A deterministic coverage check (query-term overlap, intent-specific evidence for fee/amendment/document queries, and named sections) routes to a hybrid vector fallback when gaps remain. Context fusion packs metric lines and parent chunks into a fixed **2,400-token** budget. Synthesis uses a single prompt across all systems requiring block-ID citations and an explicit abstain token; a code validator rejects out-of-context citations and unsupported numbers, allowing at most one retry.

**Baselines.** `A0` uses dense FAISS retrieval over the same child chunks; `A1` uses BM25 + dense retrieval with reciprocal rank fusion. All systems (`A0`–`A7`) share the same chunks, generator, 2,400-token context budget, citation prompt, validator, and `Answer` contract.

## 5 Evaluation

We evaluate systems using `src/evaluation/metrics.py`: `key_fact_recall` (share of gold key facts present in the answer, with exact numeric matching and $\ge 80\%$ content-word overlap), `kf_all` (strict all-facts accuracy), `evidence_recall` (share of gold evidence spans retrieved in the generator context, computed identically for graph and baseline systems), `citation_valid`, `citation_support`, abstention accuracy on unanswerable items, and per-query latency. Claim-level faithfulness is scored using an 8B judge (separate model family from the Qwen generator) cross-checked with NLI (`cross-encoder/nli-deberta-v3-small`) and calibrated against human ratings. Statistical significance is assessed via paired bootstrap 95% confidence intervals and exact McNemar tests (`src/evaluation/stats.py`).

## 6 Results — `[PENDING: fill only from Kaggle GPU RunRecords]`

| System | kf_all | key-fact recall | evidence recall | faithfulness | hallucination | p50 latency |
|---|---|---|---|---|---|---|
| A0 dense | | | | | | |
| A1 hybrid | | | | | | |
| A4 full | | | | | | |

Ablations `A2`, `A3`, `A5`, `A6`, `A7`: `[PENDING table]`. Breakdown by question type and hops: `[PENDING table]`. Error analysis by failure mode (`evaluation.stats.failure_mode`): `[PENDING table]`.

## 7 Limitations

1. **Single temporal snapshot:** The corpus reflects regulatory documents and bank schedules retrieved in November 2026 and does not track subsequent circulars or Finance Act amendments.
2. **Source concentration:** By token volume, FBR accounts for ~67% of the corpus, and bank schedules are heavily weighted toward HBL (20 of 21 bank documents) alongside Meezan Bank (1), limiting cross-bank generalization.
3. **OCR noise on scanned documents:** Gazettes (*Finance Acts 2025–2026*) and e-filing form screenshots (*Income Tax Rules, 2002*) rely on Tesseract OCR; 599 low-quality pages were excluded, and numeric values on OCR'd pages remain vulnerable to character-level OCR errors.
4. **Judge model budget exception:** While generation and extraction adhere to the 1–3B parameter budget for free T4 GPUs, claim-level faithfulness evaluation uses an 8B judge model to avoid same-family bias.
5. **Licensing and redistribution constraints:** FBR Terms of Use restrict redistribution of modified copies, SECP's `ai-train=no` prohibits fine-tuning on SECP text, and raw bank/statutory PDFs are kept private rather than redistributed in git.
6. **Rule-routed agent architecture:** The agentic flow uses deterministic rules, alias matching, and embedding similarity for query parsing, routing, and coverage checking, reserving LLM calls strictly for offline KG extraction and final answer synthesis.
