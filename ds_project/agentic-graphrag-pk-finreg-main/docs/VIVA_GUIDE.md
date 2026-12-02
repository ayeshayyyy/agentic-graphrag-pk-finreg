# Viva Guide: Agentic GraphRAG for Pakistani Financial Regulations

**Project:** Agentic GraphRAG for Pakistani Financial Regulations

**Repository:** `agentic-graphrag-pk-finreg`

**Scope:** Data preparation, EDA, preprocessing, parsing, knowledge graph construction, agentic retrieval, evaluation, and local web demonstration

**Important viva rule:** Distinguish clearly between implemented work, measured seed smoke tests, and work that is planned but not yet completed.

---

## Table of contents

1. [Project summary](#1-project-summary)
2. [Two-minute opening](#2-two-minute-opening)
3. [Problem and motivation](#3-problem-and-motivation)
4. [Research objective](#4-research-objective)
5. [Phase 1: data preparation and EDA](#5-phase-1-data-preparation-and-eda)
6. [Phase 2: system implementation](#6-phase-2-system-implementation)
   - [Direct answers to the pretrained-LLM project rubric](#64-direct-answers-to-the-pretrained-llm-project-rubric)
7. [Overall architecture](#7-overall-architecture)
8. [Corpus and data](#8-corpus-and-data)
9. [Parsing and chunking](#9-parsing-and-chunking)
10. [Knowledge graph](#10-knowledge-graph)
11. [Retrieval](#11-retrieval)
12. [Agent flow](#12-agent-flow)
13. [Generation and citation validation](#13-generation-and-citation-validation)
14. [Systems and ablations](#14-systems-and-ablations)
15. [Evaluation](#15-evaluation)
16. [Measured results](#16-measured-results)
17. [Infrastructure](#17-infrastructure)
18. [Web application](#18-web-application)
19. [Testing and repository](#19-testing-and-repository)
20. [Limitations](#20-limitations)
21. [Future work](#21-future-work)
22. [Final conclusion](#22-final-conclusion)
23. [Viva questions and answers](#23-viva-questions-and-answers)
24. [Quick viva notes](#24-quick-viva-notes)

---

## 1. Project summary

This project is an end-to-end **Agentic GraphRAG system for Pakistani financial regulation question answering**.

It processes regulatory documents from:

- the Federal Board of Revenue, FBR
- State Bank of Pakistan, SBP
- Securities and Exchange Commission of Pakistan, SECP
- HBL and Meezan Bank

The system accepts natural-language questions and tries to return:

- an answer grounded in source evidence
- source chunk citations
- source sections and pages
- the retrieval route selected
- an evidence subgraph
- latency and abstention information

The project is not a traditional ML/DL model-training exercise. It is a **pretrained-LLM RAG and agent system** that demonstrates better retrieval and grounding through parsing, graph construction, hybrid search, routing, evaluation, and validation.

---

## 2. Two-minute opening

> Pakistani financial regulations are distributed across tax laws, Finance Acts, bank charge schedules, prudential regulations, and company regulations. A user may need to combine several provisions, check amendments or superseded documents, or compare fees between periods.
>
> We built an Agentic GraphRAG system that does not rely on an LLM alone. It collects and verifies regulatory PDFs, cleans and OCR-processes them, parses their structure and tables, creates parent and child chunks, builds a provenance-backed knowledge graph, and uses dense, sparse, and graph retrieval.
>
> A LangGraph-style agent parses the question, links relevant entities, traverses the graph, checks evidence coverage, and falls back to vector retrieval when evidence is incomplete. A small open model synthesises the answer within a limited context budget. Code validates the citations and unsupported numbers before the answer is returned.
>
> The current local corpus contains 42 documents, 3,512 pages, 2,913 usable pages, and approximately 1.49 million cleaned tokens. The core implementation, tests, seed experiments, and Gradio demo are in place. The final full benchmark, complete GPU KG extraction, dev/test judge runs, and public deployment remain pending.

---

## 3. Problem and motivation

### Why is a special system needed?

Legal and regulatory material has characteristics that make ordinary document search inadequate:

- information is spread across multiple documents
- documents refer to amendments and superseded regulations
- tables contain fees, amounts, limits, and periods
- sections and sub-sections must be preserved
- document versions are important
- one question may require several evidence passages
- answers must be traceable to a source
- hallucinated legal or financial advice can be harmful

### Example questions

- What does HBL charge for an L/C amendment?
- Did a fee change between January-June and July-December 2026?
- Which documents are required for a process?
- What did the Finance Act change in Section 149?
- Which provisions apply to SME financing?
- Is an SBP regulation still current or superseded?

### Research aim

The main claim to test is that a structure-aware knowledge graph plus agentic routing can outperform well-built dense and hybrid RAG baselines on multi-hop regulatory questions under a fixed context budget and with free or low-cost GPUs.

The project does not assume this claim is already proven. Its small seed run is explicitly treated as a smoke test.

---

## 4. Research objective

The project is designed around the following objectives:

1. Build a real Pakistani financial-regulation corpus.
2. Clean and structure scanned and text-layer documents.
3. Build a provenance-rich knowledge graph.
4. Develop dense, sparse, and hybrid retrieval.
5. Implement graph traversal and agentic routing.
6. Compare several system configurations fairly.
7. Measure key-fact correctness, evidence recall, citation support, abstention, and latency.
8. Provide a usable website.
9. Identify limitations and failure modes.
10. Produce a reproducible paper-ready implementation.

The final benchmark will use questions written from source PDFs by people who do not use the knowledge graph while writing those questions. This is intended to prevent benchmark circularity.

---

## 5. Phase 1: data preparation and EDA

## 5.1 Phase 1 goal

Phase 1 converted unstructured PDFs into an organised, measurable, and reusable dataset.

Phase 1 outcomes:

- a verified document manifest
- page-level triage
- OCR for scanned pages
- text cleaning
- document metadata
- duplicate and near-duplicate detection
- exploratory data analysis
- numerical feature normalisation and scaling
- visualisations
- a written findings report
- notebooks with visible outputs
- processed metadata and requirements

## 5.2 Corpus collection

The project uses three collection approaches:

### Automated collection

Automated collection was allowed for:

- FBR
- HBL
- Meezan Bank

The crawler:

- uses a documented user agent
- records retrieval dates
- computes hashes
- reruns safely
- skips completed files
- records source and listing URLs

### Manual collection

SBP and SECP refused automated access. The project respected those restrictions and used manual browser downloads followed by a manual-import command.

Manual imports require:

- the PDF filename
- regulator
- publisher
- title
- source URL
- document type
- version date
- licence note

### Verification

The manifest stores the SHA-256 hash of every document. Verification calculates the hash again and rejects changed or missing files.

Useful commands:

```powershell
python -m ingest.scrape --dry-run
python -m ingest.scrape --source all
python -m ingest.scrape --manual-import
python -m ingest.scrape --verify
```

Raw PDFs are not committed to Git.

## 5.3 Data access and licence handling

The data-source policy is recorded in [docs/data_sources.md](data_sources.md).

Important terms:

- FBR text may not be freely republished; the project keeps raw FBR files private.
- SECP declares `ai-train=no` and uses `use=reference`.
- SECP text is therefore allowed for retrieval only, not fine-tuning or training.
- Bank publication terms had not been fully reviewed, so raw bank PDFs are kept private.
- SBP and SECP are never accessed by bypassing a refusal or spoofing a browser.

The raw-data dataset can be distributed as a private Kaggle dataset where legally and practically appropriate. The GitHub repository contains code and metadata rather than the raw document text.

## 5.4 Corpus statistics

The expanded current corpus contains:

| Regulator | Publisher | Documents | Pages | Usable pages | Cleaned tokens |
|---|---|---:|---:|---:|---:|
| BANK | HBL and Meezan | 21 | 318 | 318 | 272,944 |
| FBR | Federal Board of Revenue | 5 | 2,674 | 2,077 | 997,944 |
| SBP | State Bank of Pakistan | 14 | 223 | 222 | 102,334 |
| SECP | SECP | 2 | 297 | 296 | 115,165 |
| **Total** | | **42** | **3,512** | **2,913** | **1,488,387** |

The original 26-document Phase 1 snapshot was:

| Source | Documents | Pages | Usable pages | Usable tokens |
|---|---:|---:|---:|---:|
| HBL | 20 | 296 | 296 | 258,963 |
| Meezan | 1 | 22 | 22 | 13,981 |
| FBR | 5 | 2,674 | 2,072 | 995,602 |
| SBP/SECP | 0 | 0 | 0 | 0 |
| **Total** | **26** | **2,992** | **2,390** | **1,268,546** |

For the viva, describe 42 documents as the current final snapshot. State that the detailed historical [phase1_findings.md](../reports/phase1_findings.md) belongs to the 26-document snapshot and should not be cited as an analysis of the expanded corpus.

## 5.5 Page triage

The first processing step classified pages into:

- text
- scanned
- blank

A raw character count was not sufficient. For example, repeated Gazette headings could make scanned pages appear to contain some text.

The triage therefore considered:

- characters after repeated-header removal
- body-character count
- rendered ink ratio
- text-layer availability

A low-character page with sufficient ink was classified as scanned. Pages with almost no text and almost no ink were classified as blank.

The result is stored in `data/processed/triage.csv`.

## 5.6 OCR

Scanned pages were processed using:

- Tesseract OCR
- Pypdfium2 for page rendering
- Cached per-page OCR output
- A quality check against text-layer vocabulary

The OCR pipeline:

1. Render a scanned PDF page.
2. Run OCR.
3. Cache the result.
4. Compare OCR words with text-layer vocabulary.
5. Flag low-validity pages.
6. Exclude unusable pages from the cleaned corpus.

Original 26-document snapshot:

- 1,165 scanned pages
- 602 low-quality OCR pages flagged
- 547 of the 602 came from Rules screenshots or form pages
- 69 empty pages after cleaning

Current expanded snapshot:

- 1,175 scanned pages
- all scanned pages had OCR output
- 599 low-quality pages were flagged
- 70 empty pages were found

## 5.7 Text cleaning

Text cleaning included:

1. Unicode NFKC normalisation
2. Ligature replacement
3. Quote normalisation
4. Dash normalisation
5. Whitespace collapse
6. De-hyphenation across line breaks
7. Header removal
8. Footer removal
9. Page-number removal
10. Empty-page removal
11. Metadata cleanup

Repeated lines appearing on at least 20% of a document's pages were treated as headers or footers.

Metadata cleaning included:

- normalising `doc_type`
- deriving year from version date, title, or text
- reporting missing or inconsistent fields
- identifying status where possible
- retaining superseded periods for temporal questions

## 5.8 Duplicate detection

Exact duplicates were checked using SHA-256.

Near-duplicates were found using document text similarity. HBL schedules of charges are near-duplicates because they share a common format and most charges.

Near-duplicates were:

- flagged rather than deleted
- retained for temporal-comparison questions
- marked as possible replacements or superseded versions

This is important because the difference between two periods is often the answer to the question.

## 5.9 Exploratory data analysis

The project created visualisations for:

- document composition
- document types
- pages per document
- text versus scanned pages
- OCR quality
- token length distribution
- document similarity
- feature correlation
- top terms by regulator
- numeric and fee density
- year distribution
- scaling before and after
- PCA of document features

The Phase 1 report and notebooks explain these findings.

## 5.10 Major original Phase 1 findings

The original report found the following:

1. Scanned pages were a major part of the FBR corpus, not an edge case.
2. OCR worked reasonably for Gazette scans but not for screenshot-like Rules forms.
3. Bank documents were numerous but FBR remained dominant in usable tokens.
4. Document sizes spanned multiple orders of magnitude.
5. PDF pages could exceed the embedder limit and should not be used directly as chunks.
6. Bank pages had more currency and fee density than FBR pages.
7. Bank and tax documents had different vocabularies.
8. HBL schedules were near-copies and needed period-aware handling.
9. Page count and total token count were highly correlated.
10. Numeric document features needed log transformation and scaling.
11. PCA showed that text length and document family strongly influenced document features.

## 5.11 Normalisation and scaling

Text was cleaned and normalised, but no global Min-Max scaling was applied to text.

Numerical features included:

- pages
- tokens
- tokens per page
- numeric-token share
- table-line share
- heading-line share
- mean words per line
- currency mentions per page

For skewed features, the project used:

```text
log1p transformation
-> StandardScaler
-> MinMaxScaler
```

The final output was:

- raw values
- z-score values
- zero-to-one values

This prevented a large feature such as total tokens from dominating smaller features.

## 5.12 Phase 1 outputs

Phase 1 produced:

- `notebooks/01_data_cleaning.ipynb`
- `notebooks/02_eda.ipynb`
- `notebooks/03_preprocessing.ipynb`
- `reports/phase1_findings.md`
- `reports/figures/`
- `data/processed/triage.csv`
- `data/processed/documents.csv`
- `data/processed/doc_features_raw.csv`
- `data/processed/doc_features.csv`
- `requirements.txt`
- an updated README

Raw text remained private.

---

## 6. Phase 2: system implementation

## 6.1 Phase 2 goal

Phase 2 built the full question-answering system:

```text
PDF corpus
-> cleaning
-> parsing
-> chunks
-> knowledge graph
-> embeddings
-> retrieval
-> graph traversal
-> context fusion
-> LLM synthesis
-> citation validation
-> web interface
-> evaluation
```

Phase 2 is not model training. It is a pretrained-LLM pipeline.

## 6.2 What is implemented

The following are implemented:

- structural parsing
- bank table parsing
- parent and child chunking
- rule-based knowledge graph construction
- dense FAISS retrieval
- BM25 sparse retrieval
- reciprocal-rank-fusion hybrid retrieval
- entity linking
- graph traversal
- coverage routing
- vector fallback
- multiple system configurations
- answer synthesis
- citation validation
- RunRecord generation
- automatic metrics
- statistical tooling
- a Gradio demonstration
- GPU notebooks
- 69 passing tests

## 6.3 What remains

The following remain pending or incomplete:

- full 300–500-question QA benchmark
- gold KG chunk annotation
- GPU LLM KG extraction
- merged reviewed LLM extraction facts
- full dev experiments
- full test experiments
- faithfulness judge runs
- human evaluation
- final paper results
- final 42-document Phase 1 refresh
- public deployment
- final licence review
- M4 code and KG freeze
- final end-to-end reproduction

---

## 6.4 Direct answers to the pretrained-LLM project rubric

This section gives a viva-ready answer to each of the expected Phase 2 requirements. The wording separates what is implemented and measured from what is not yet a completed experiment.

### 6.4.1 Pipeline design: model, embeddings, vector store, chunks, prompts, and agent

**Viva answer:**

> This is a pretrained-LLM RAG project, so I did not train a model from scratch. The main answer generator is Qwen2.5-1.5B-Instruct, with Qwen2.5-3B-Instruct available for the A7 ablation and the KG-extraction notebook. I use BAAI/bge-small-en-v1.5 embeddings, with normalised vectors in a FAISS inner-product index. BM25 provides lexical retrieval, and reciprocal rank fusion combines BM25 and dense rankings in the hybrid baseline.
>
> Documents are parsed by structure rather than split blindly by page. Embedded child chunks are capped at about 450 BGE tokens, below the embedder's 512-token limit, and linked to parent chunks of up to about 800 tokens for richer answer context. Bank table values are also represented as structured MetricTuples so fee questions can use exact values.
>
> The query parser is rule-based and extracts entities, bank/regulator names, document hints, section numbers, years, periods, and question intent. The agent links those entities to the graph, traverses up to two hops, checks evidence coverage, and invokes vector fallback when the graph context has gaps. It fuses evidence into a shared 1,500-token budget and at most six blocks. Qwen synthesises from those blocks using a shared citation-and-abstention prompt. Code then checks citation IDs, numbers, and textual grounding, with at most one retry.
>
> We chose this design because the corpus contains hierarchy, tables, amendments, and periods that plain semantic search can miss; BGE-small and Qwen 1.5B also fit the project's low-cost/free-T4 constraints. The graph adds relationships and provenance, while dense and lexical retrieval provide complementary fallbacks.

| Component | Current choice | Why it is used |
|---|---|---|
| Main generator | Qwen2.5-1.5B-Instruct | Small open model intended for low-resource inference |
| Larger generator/extractor candidate | Qwen2.5-3B-Instruct | A7 comparison and optional structured KG extraction |
| Embeddings | `BAAI/bge-small-en-v1.5` | Small, CPU-capable sentence embeddings |
| Vector index | FAISS inner-product index over normalised vectors | Fast dense retrieval; inner product corresponds to cosine similarity for normalised vectors |
| Sparse retrieval | BM25Okapi | Strong for exact section IDs, codes, names, and terms |
| Hybrid fusion | Reciprocal rank fusion, `k=60` | Combines rank lists without requiring their raw scores to share a scale |
| Graph | NetworkX `MultiDiGraph` | Stores typed, directed relations and multiple provenance-bearing edges |
| Chunking | Child <=450 tokens; parent <=800 tokens | Avoids embedder truncation while retaining context for generation |
| Context | 1,500 tokens, at most six blocks | Same evidence budget across comparison systems |
| Agent | LangGraph-style state flow | Makes parse, link, traversal, coverage, fallback, synthesis, and validation explicit |
| UI | Gradio | Provides a local cached demo and live-inference option |

### 6.4.2 Experiments: what was compared and what was not

**Viva answer:**

> I implemented multiple retrieval and agent configurations and ran them on a 20-question seed set. A0 is dense FAISS RAG, A1 is BM25 plus dense hybrid RAG, A2 is graph-only, A3 removes table metrics, A4 is the full routed GraphRAG, and A5 disables the coverage-routing decision. A6 supports a hand-corrected graph and A7 uses a 3B generator, but those configurations do not yet have final benchmark results.
>
> The current seed experiment compares A0, A1, and A4 with the same questions and a controlled context budget. I also measured retrieval-only evidence recall for A0-A5. The infrastructure spike compared 1.5B, 3B, and 8B memory/performance and tested constrained versus unconstrained JSON. We did not complete a systematic chunk-size sweep, a prompt-version ablation, or a full answer-quality comparison of 1.5B versus 3B. Those should not be claimed as completed.

#### Seed generation comparison (GPU)

The seed contains 20 questions: 18 answerable and 2 unanswerable. `kf_all` is the share of items for which every required key fact was present.

| Configuration | `kf_all` / key-fact recall | Evidence recall | Citation support | Citation valid | P50 latency |
|---|---:|---:|---:|---:|---:|
| A0: dense FAISS | 5.56% | 66.67% | 40.00% | 85.00% | 3.395 s |
| A1: BM25 + dense hybrid | 27.78% | 83.33% | 83.33% | 95.00% | 3.632 s |
| A4: full routed GraphRAG | 38.89% | 72.22% | 80.00% | 80.00% | 2.584 s |

These are small-sample smoke-test results, not final test-set results. A4 had the highest strict correctness in this run; A1 had the highest evidence recall and citation validity. A4's numerical lead does not establish that it is generally better.

#### Retrieval-only evidence recall

| Configuration | Evidence recall |
|---|---:|
| A0: dense | 66.7% |
| A1: hybrid | 83.3% |
| A2: graph-only | 72.2% |
| A3: graph without metrics | 72.2% |
| A4: full | 72.2% |
| A5: no routing | 77.8% |

#### Infrastructure/model-format experiment

The T4 spike measured Qwen2.5-1.5B, Qwen2.5-3B, and Granite 3.1 8B judge memory and generation behaviour. For constrained JSON:

| Model | Valid JSON without Outlines | Valid JSON with Outlines |
|---|---:|---:|
| Qwen2.5-1.5B | 1/4 | 4/4 |
| Qwen2.5-3B | 3/4 | 4/4 |

Peak VRAM was 1.54 GB for 1.5B, 2.33 GB for 3B, and 5.57 GB for the 8B judge.

#### Experiment gaps to acknowledge

- The full dev and test comparisons have not been completed.
- The 300–500-item double-reviewed benchmark is not complete; only the 20-item seed exists.
- There is no controlled chunk-size sweep. Current chunk limits are design choices, informed by the embedder limit and measured parser checks.
- There is no controlled prompt-version ablation. A shared prompt is used to keep system comparisons fair; prompt fixes were made during development, but not evaluated as a formal prompt experiment.
- There is no completed answer-quality comparison on the same benchmark between the 1.5B and 3B generators.
- A6 requires reviewed, hand-corrected KG data and does not yet have final results.

### 6.4.3 Evaluation: questions, metrics, and current evidence

**Viva answer:**

> I evaluate with a 20-question seed set containing answerable and unanswerable questions, with required key facts and source evidence. I measure strict all-key-facts correctness, key-fact recall, evidence recall in the context passed to the generator, citation validity, citation support, abstention, and response latency. These metrics evaluate both retrieval and answer behaviour rather than relying on a subjective statement that the demo works.
>
> On the current GPU seed smoke test, A0, A1, and A4 had strict correctness of 5.56%, 27.78%, and 38.89%, respectively. Evidence recall was 66.67%, 83.33%, and 72.22%. The CPU A0-versus-A4 comparison showed a numerical improvement for A4, but the paired bootstrap confidence interval included zero and McNemar's p-value was 0.69. Therefore, I cannot claim statistically significant superiority. These results show the pipeline runs and expose failure modes; they are not a replacement for the planned full benchmark.

Metrics are calculated as follows:

| Metric | What it answers |
|---|---|
| Key-fact recall | How many required facts appear in the generated answer |
| `kf_all` | Whether every required key fact is present |
| Evidence recall | Whether gold source evidence was supplied to the generator |
| Citation validity | Whether citations and numeric claims pass code validation |
| Citation support | Whether cited blocks contain gold evidence or key facts |
| Abstention | Whether the model abstains on unanswerable questions and answers answerable ones |
| P50 / mean latency | How long the system takes to answer |

The current test set is **not** a held-out final test set. The QA tools, stratified split, and test-lock mechanism exist, but the larger QA authoring and final runs remain pending.

### 6.4.4 Limitations and analysis: where it fails

**Viva answer:**

> The most visible failures are selecting the wrong row from a fee table when similar amounts occur close together, missing amendments, failing temporal comparisons, and occasionally missing an entity or section during linking. The 1.5B generator can also abstain on answerable items or answer unanswerable ones. OCR quality is uneven, and low-quality OCR pages can damage retrieval. The graph is currently rule-built; LLM extractions have not been merged, and the final benchmark and judge/human calibration are still pending.
>
> I would improve the system by disambiguating table rows with stronger row/column and product matching, improving entity linking and amendment relations, adding reviewed LLM-extracted graph facts, tuning only against a proper dev set, calibrating abstention, and evaluating on a larger double-reviewed benchmark. I would then run the locked test set once after freezing the code and prompts.

| Limitation | Evidence/current impact | Improvement |
|---|---|---|
| Small seed QA | 20 items are too few for reliable generalisation claims | Build 300–500 source-grounded questions and double-review them |
| Similar fee rows | A real amount can be cited from the wrong row | Improve table row/column context, entity matching, and period filtering |
| Amendment weakness | Amendment questions are often missed by current systems | Improve amendment parsing, edge validation, and targeted retrieval |
| Temporal comparisons | Period comparisons may retrieve one version but not both | Add explicit two-period retrieval checks and evaluate on temporal items |
| Entity linking | Some definitions/provisions are not linked to the correct KG node | Expand aliases, evaluate linker recall, and review candidate matches |
| Small generator | 1.5B model has limited reasoning and weak abstention | Compare larger models on the same fixed benchmark |
| OCR noise | Low-quality pages can contribute noisy text | Improve page-level OCR quality gates and manual review of important pages |
| LLM KG extraction | No LLM extraction records are merged yet | Annotate gold chunks, run the GPU bake-off, and score precision/recall |
| Incomplete evaluation | No final dev/test, judge, or human rating results | Complete dev tuning, lock and run test once, then calibrate judge against raters |
| Corpus/licence status | Some source metadata and licences need confirmation | Verify sources and document per-source sharing/training rules |

### 6.4.5 Prompts, configs, and reproducibility

**Viva answer:**

> Prompts and implementation settings are stored in the repository. The answer system prompt, context packing, citation labels, and validator are in `src/agents/answer.py`. The system configurations A0–A7, hop limit, retrieval mode, routing flag, context budget, and time budget are in `src/agents/flow.py`. Retrieval settings and the embedder/index logic are in `src/retrieval/index.py`. LLM backends and model loading are in `src/llm/backends.py`. The GPU notebooks and their README document GPU-specific setup and jobs.
>
> We use the same answer prompt, context budget, and citation validator across systems to make retrieval comparisons fair. We did not complete a formal prompt-version ablation, so I would describe prompt iteration as implementation refinement, not as a measured experiment.

| What to inspect | Repository location |
|---|---|
| System prompt, context budget, block labels, validation | `src/agents/answer.py` |
| A0–A7 settings, routing, hop limit, time budget | `src/agents/flow.py` |
| BGE model, FAISS, BM25, RRF | `src/retrieval/index.py` |
| HF, Ollama, and canned LLM backends | `src/llm/backends.py` |
| GPU job setup and model notes | `gpu/README.md` and `gpu/*.ipynb` |
| Dependencies and optional extras | `pyproject.toml` and `requirements.txt` |
| Corpus source and hash metadata | `data/raw/manifest.csv` |
| QA writing rules | `docs/qa_annotation_guide.md` |
| Evaluation metrics | `src/evaluation/metrics.py` |

The notebooks and configs are in Git. Private data products such as raw PDFs, extracted text, indexes, and GPU bundles are excluded from Git and shared through private storage.

### 6.4.6 API keys and `.env`

**Viva answer:**

> The current default pipeline does not require an external paid LLM API key. The Hugging Face model used is public and can be downloaded without a token under ordinary access; Ollama runs locally; and the canned backend is for tests. The code selects a backend using a CLI argument or the optional `PKFINREG_LLM` environment variable. `PKFINREG_RUNS` can optionally change where evaluation outputs are written.
>
> `.env` is listed in `.gitignore`, so a local secret file is not committed. At the time this guide was updated, the repository does not contain a `.env.example`, and the Python code does not load `.env` automatically. Therefore, I should not claim that `.env.example` is already implemented. No API key is required for the documented public-model/local workflows. If a private model or gated service is used later, its token must be supplied through a local environment variable or approved secret manager, never committed to Git. The release checklist should add a minimal example file if environment-based setup is formally required.

Current relevant environment variables:

| Variable | Required? | Purpose |
|---|---|---|
| `PKFINREG_LLM` | No | Default backend/model if the CLI does not specify one; defaults to `canned` |
| `PKFINREG_RUNS` | No | Optional override for the evaluation run-output directory |
| `HF_TOKEN` | No for current public models | Only relevant if a future model or resource requires Hugging Face authentication; never commit a value |

The repository ignores `.env`. An example file must contain names and placeholder values only, never actual credentials.

### Short combined answer for the examiner

> This is a pretrained-LLM project, not a model-training project. Its implemented pipeline combines Qwen2.5-1.5B generation, BGE-small embeddings, FAISS dense retrieval, BM25, NetworkX graph traversal, a rule-routed LangGraph workflow, parent-child chunking, a shared citation prompt, and code-based validation. We ran seed comparisons among dense, hybrid, and full GraphRAG systems, plus retrieval-only and T4 constrained-output tests. On the 20-item GPU seed, A4 had the highest strict correctness, while A1 had the highest evidence recall and citation validity. The CPU A0/A4 difference was not statistically significant, so the results are preliminary. The main failures are fee-row confusion, amendments, temporal comparisons, entity linking, and abstention. Prompts and configs are in the repository. The default local/public-model setup needs no paid API key; `.env` is ignored, but an `.env.example` has not yet been added.

---

## 7. Overall architecture

```text
Raw and verified PDFs
        |
        v
Page triage and OCR
        |
        v
Cleaning and metadata
        |
        v
Structural and table parsing
        |
        v
Parent and child chunks
        |
        +-------------------------+
        |                         |
        v                         v
Knowledge graph          BGE embeddings
        |                         |
        +-----------+-------------+
                    |
                    v
           Query parsing
                    |
                    v
    Entity linking and graph traversal
                    |
                    v
       Coverage check
                    |
         covered | gaps
                    v
          Vector fallback
                    |
                    v
            Context fusion
                    |
                    v
          LLM synthesis
                    |
                    v
        Citation validation
                    |
                    v
          Answer and sources
                    |
                    v
            Gradio website
```

The key idea is separation of responsibilities:

- rules extract structure
- embeddings retrieve semantic passages
- the graph adds relationships
- the agent decides whether retrieval coverage is sufficient
- the LLM synthesises an answer
- code validates structure and grounding

---

## 8. Corpus and data

## 8.1 Corpus categories

The expanded corpus includes:

- tax ordinances
- tax rules
- Finance Acts
- bank schedules of charges
- bank addenda
- HBL conventional schedules
- HBL Islamic schedules
- Meezan schedules
- SBP prudential regulations
- SBP circulars
- AML/CFT/CPF regulations
- SECP company and dividend regulations

## 8.2 Curated data

The [curated corpus draft](corpus.md) lists 28 candidate documents even though the original target was 15–20. The 28-item list is not yet a settled final curation.

Questions in the future benchmark should be balanced among:

- fee lookup
- provision lookup
- definition
- exception
- amendment
- temporal comparison
- cross-document
- required documents
- unanswerable out-of-corpus
- unanswerable not stated

## 8.3 QA benchmark

A 20-item seed QA set exists in `data/seed/qa_seed.jsonl`.

It includes:

- answerable questions
- unanswerable questions
- key facts
- evidence spans
- quotes
- question type
- hop count
- source document and page information

The intended full benchmark is 300–500 questions with about 10% unanswerable items.

The benchmark design includes:

- source-only authoring
- second-reviewer scoring
- Cohen's kappa
- gold evidence
- gold key facts
- stratified dev/test splitting
- a locked test split

The test split should remain locked until the code, KG, prompts, and context budget are frozen.

## 8.4 Private data and bundles

The repository must not contain:

- raw PDFs
- full extracted text
- OCR text
- chunk JSONL
- vector indexes
- private GPU bundles
- answer JSONL with document context
- `.env` files
- API keys

These are kept private or rebuilt locally.

---

## 9. Parsing and chunking

## 9.1 Structural parsing

Statutes are divided into:

- schedule
- chapter
- part
- section
- sub-section
- footnote

Footnotes are retained because they contain amendment history.

Finance Acts and circulars require special handling because they can reference or replace existing sections.

## 9.2 Bank table parsing

Bank schedules are parsed by:

- extracting PDF tables
- preserving heading paths
- associating column headers with rows
- retaining period
- retaining page
- extracting exact numeric values
- attaching values to stable chunk IDs

This produces a `MetricTuple`.

A `MetricTuple` represents:

- product or entity
- metric or fee name
- value
- year or period
- page
- source chunk

## 9.3 Parent and child chunks

The project uses hierarchical chunks:

### Child chunks

- embedded for retrieval
- maximum approximately 450 BGE-small tokens
- short enough for the 512-token embedder limit
- linked to parent chunks

### Parent chunks

- sent to the LLM
- maximum approximately 800 tokens
- retain section and document context
- can contain one or more child chunks

This design prevents text from being silently truncated by the embedding model.

## 9.4 Parsing measurements

The expanded parse report covers:

- 15,453 units
- 5,388 parents
- 7,382 children
- maximum child length 447 tokens
- 11,182 bank metrics

An earlier parse report measured:

- 4,703 parents
- 6,460 children
- maximum child length 450 tokens
- zero children over the limit

## 9.5 Parsing accuracy

Section and heading correctness was measured on 10 pages per document family.

| Family | Correct |
|---|---:|
| Income Tax Ordinance | 10/10 |
| Income Tax Rules | 10/10, with one container error |
| Finance Acts | 10/10 |
| Bank schedules | 9/10 |
| **Overall** | **39/40 = 97.5%** |

Table values were measured at:

- 11,182 extracted MetricTuple values
- 11,182 values found verbatim on their PDF pages
- 100% exactness

Exactness proves that values are copied accurately. It does not prove that every row-to-column association is correct.

---

## 10. Knowledge graph

## 10.1 Graph implementation

The knowledge graph is stored using NetworkX `MultiDiGraph`.

The graph uses Pydantic contracts for nodes and edges and stores:

- canonical names
- aliases
- node properties
- source chunk
- source section
- source page
- extractor
- confidence

## 10.2 Node types

The ontology contains:

- `Regulator`
- `Regulation`
- `Provision`
- `Product`
- `Metric`
- `Entity`
- `RequiredDocument`
- `Condition`

### Regulator

Examples:

- FBR
- SBP
- SECP
- HBL
- Meezan

### Regulation

One node represents a document or source PDF.

### Provision

A provision represents a section, sub-section, rule, circular, or regulatory statement.

### Metric

A metric represents a fee, amount, limit, rate, or table value.

### Product

A product represents a bank service or regulatory product.

### RequiredDocument

A required document represents an identity document, certificate, form, or evidence.

## 10.3 Relations

Main relations:

- `PART_OF`
- `GOVERNED_BY`
- `APPLIES_TO`
- `REQUIRES_DOC`
- `CONDITIONED_ON`
- `EXCEPTED_IF`
- `LIMIT_SET_TO`
- `AMENDS`
- `SUPERSEDES`

## 10.4 Provenance

Every edge has source information. The project reports zero edges lacking chunk provenance.

Provenance enables:

- source tracing
- explainable graph evidence
- chunk-level citations
- extraction debugging
- amendment auditing

## 10.5 Rule-based graph extraction

The rule-based graph extraction uses:

- document structure
- section hierarchy
- table rows
- amendment footnotes
- Finance Act language
- circular references
- schedule periods
- SBP regulatory codes

## 10.6 LLM graph extraction

LLM extraction code and a GPU notebook are implemented.

The intended extraction model is Qwen2.5-3B-Instruct, and the output schema is narrower and more constrained than free triple extraction.

The 30-chunk gold extraction set exists, but annotation and bake-off scoring are not complete.

Currently:

- zero LLM extraction records are merged
- zero reviewed entity merges are applied
- rule-based graph extraction is active

## 10.7 Graph statistics

The expanded graph currently contains:

- 13,907 nodes
- 15,828 edges
- 328 `AMENDS` edges
- 9 `SUPERSEDES` edges
- 10,746 `LIMIT_SET_TO` edges
- 0 edges missing chunk provenance

Node distribution:

| Node type | Count |
|---|---:|
| Metric | 10,619 |
| Provision | 1,779 |
| Product | 1,462 |
| Regulation | 42 |
| Entity | 2 |
| Regulator | 3 |

---

## 11. Retrieval

## 11.1 Embedding model

The embedder is `BAAI/bge-small-en-v1.5`.

Reasons:

- relatively small
- CPU-efficient
- MIT-licensed
- suitable for 512-token embedding limits
- compatible with FAISS and sentence-transformers

Only child chunks are embedded.

The query uses a retrieval instruction prefix:

```text
Represent this sentence for searching relevant passages:
```

## 11.2 Dense retrieval

Dense retrieval uses normalised embeddings and FAISS inner-product search.

Normalised vectors make inner product function like cosine similarity.

Advantages:

- semantic matching
- paraphrase understanding
- concept matching

Limitations:

- exact identifiers may be lost
- fee values may be ambiguous
- definitions can rank poorly

## 11.3 BM25 retrieval

BM25 is lexical retrieval based on term frequency and inverse document frequency.

It is useful for:

- exact section numbers
- exact fee names
- SBP regulation codes
- bank names
- acronyms
- specific product terms

## 11.4 Hybrid retrieval

Hybrid retrieval combines:

1. dense rankings
2. BM25 rankings
3. reciprocal rank fusion

RRF formula:

\[
score(c) = \sum_{\text{rankings}} \frac{1}{k+\text{rank}(c)}
\]

The project uses `k = 60`.

## 11.5 Graph re-ranking

Graph evidence is re-ranked with a combination of:

- graph traversal score
- chunk similarity
- query terms
- candidate document restrictions
- period restrictions

The graph score and embedding similarity are each weighted 50%.

## 11.6 Entity linking

Entity linking has several stages:

1. exact aliases
2. document hints
3. section or regulation IDs
4. node embedding similarity

Node types used for linking include:

- Provision
- Product
- Entity
- RequiredDocument
- Regulation

---

## 12. Agent flow

## 12.1 LangGraph-style state graph

The agent flow is conceptually:

```text
parse
  -> link
  -> traverse
  -> coverage
       |
       +-> covered: fuse
       |
       +-> gaps: fallback
              |
              v
             fuse
              |
              v
          synthesize
              |
              v
             end
```

The implementation is in [src/agents/flow.py](../src/agents/flow.py).

## 12.2 Query parsing

The [query parser](../src/agents/query.py) extracts:

- bank names
- regulators
- document hints
- section numbers
- rule numbers
- years
- H1/H2 periods
- fee intent
- amendment intent
- document requirement intent
- definition intent
- general intent
- entities

It uses regular expressions, dictionaries, aliases, and Pydantic structures, not an LLM.

This improves reliability for 1.5B models.

## 12.3 Traversal

Traversal:

- starts from linked entity seeds
- allows up to two hops
- applies edge weights
- penalises highly connected hub nodes
- skips superseded documents unless a period is named
- ranks graph evidence
- collects matching metrics

The code also filters table metrics according to question terms such as:

- annual
- issuance
- withdrawal
- transfer
- opening
- amendment

## 12.4 Coverage checking

The coverage node calculates:

- question-term coverage
- number of evidence chunks
- fee evidence presence
- amendment evidence presence
- required-document evidence
- named sections

It returns a coverage score and a list of gaps.

## 12.5 Vector fallback

If graph coverage is insufficient, the system runs a hybrid or dense fallback.

Examples of gaps:

- term coverage below 60%
- fewer than two evidence chunks
- fee requested but no amount found
- amendment requested but no amendment evidence
- required documents asked but not found
- named section missing

## 12.6 Wall-clock guard

The flow has a wall-clock budget of 120 seconds in the default configuration.

If time runs out, it proceeds to synthesis with the evidence already collected.

## 12.7 Trace

Every answer has a full trace showing:

- parse
- link
- traverse
- coverage
- route
- fusion
- synthesis
- validation
- latency

This makes routes and failures explainable.

---

## 13. Generation and citation validation

## 13.1 Generator

The primary generator is:

- Qwen2.5-1.5B-Instruct

The system also supports:

- Qwen2.5-3B-Instruct for A7
- Ollama local inference
- Hugging Face inference
- canned responses
- retrieval-only evaluation

## 13.2 Why a small open model?

The project targets free T4 GPUs and low-cost demonstration.

Small models:

- use less VRAM
- download and run faster
- suit reproducible free-GPU notebooks
- may use constrained JSON
- reduce paid-API dependency

The trade-off is weaker arithmetic, paraphrasing, abstention, and row selection.

## 13.3 Context budget

The shared context budget is 1,500 tokens.

The default maximum is six context blocks.

Metric lines receive priority because fee and table questions need exact values.

Parent chunks are sent when they fit. Child chunks are sent if the parent cannot fit.

## 13.4 Prompting

The common prompt tells the model to:

- use only the numbered context
- answer in one to four sentences
- end sentences with block numbers
- copy numbers exactly
- answer only from the evidence
- reply `INSUFFICIENT_CONTEXT` when evidence is absent

Small models cannot reliably copy long chunk IDs. Therefore:

- the prompt uses `[1]`, `[2]`, and `[3]`
- the code converts those labels to stable child chunk IDs
- the answer stores final chunk citations

## 13.5 Citation validation

Citation validation is code-based, not LLM-judged.

The validator checks:

1. There is at least one citation.
2. Every citation refers to a block in the context.
3. There is answer text rather than citations alone.
4. All numbers in the answer occur in the cited blocks or question.
5. At least 60% of answer content words occur in cited text or the question.

If validation fails, there is at most one retry with the unresolved errors included.

## 13.6 Abstention

An answer may say exactly:

```text
INSUFFICIENT_CONTEXT
```

This is expected for unanswerable questions.

The project does not claim perfect abstention. Its seed runs show that small models can abstain incorrectly or fail to abstain.

---

## 14. Systems and ablations

The project uses several fair comparisons.

| System | Retrieval/configuration |
|---|---|
| A0 | Dense FAISS RAG |
| A1 | BM25 + dense hybrid RAG |
| A2 | Graph-only retrieval |
| A3 | Graph retrieval without table metrics |
| A4 | Full agentic GraphRAG |
| A5 | GraphRAG with routing disabled |
| A6 | A4 with hand-corrected KG |
| A7 | A4 using a 3B generator |

All systems share:

- child chunks
- parent lookup
- 1,500-token context budget
- maximum six blocks
- synthesis prompt
- citation validator
- answer contract
- QA items

The system comparisons isolate the effect of retrieval and routing.

### A0 dense RAG

Uses FAISS over child chunks and provides a semantic baseline.

### A1 hybrid RAG

Combines dense and BM25 retrieval.

### A2 graph-only

Traverses the KG but does not execute vector fallback.

### A3 no table metrics

Uses graph traversal but removes table MetricTuple evidence.

### A4 full system

Uses graph traversal, table metrics, coverage, and vector fallback.

### A5 no routing

Always combines graph and vector retrieval without the coverage decision.

### A6 hand-corrected KG

Uses an optional corrected KG for an upper-bound or oracle-style analysis.

### A7 3B generator

Uses the A4 architecture but a Qwen2.5-3B-Instruct generator.

---

## 15. Evaluation

## 15.1 Why exact match is not sufficient

Long regulatory answers are not naturally binary. The project therefore uses key-fact metrics instead of only exact match.

## 15.2 Key-fact recall

For each key fact:

- required numbers must be in the answer
- textual facts require at least 80% of content words
- facts are matched against the answer

Numeric facts are normalised:

```text
Rs. 1,400/- becomes 1400
```

## 15.3 Strict all-facts correctness

`kf_all` equals 1 only if every required key fact is present.

This is stricter than key-fact recall.

## 15.4 Evidence recall

Evidence recall measures whether gold evidence is included in the context sent to the generator.

An evidence quote is recalled if:

- the normalised quote exists in a sent block, or
- 85% of its content words occur in one block

If only a document and page are given, the context block must match that source.

Evidence recall is calculated identically for all systems.

## 15.5 Citation validity

Citation validity measures whether:

- citations refer to the context
- numbers are supported
- the answer is sufficiently grounded
- a validation retry corrected or failed to correct a problem

## 15.6 Citation support

A citation is supported if:

- it contains a key fact, or
- it contains a gold evidence quote

## 15.7 Abstention

Abstention is split into:

- abstention rate on answerable items
- abstention rate on unanswerable items

The ideal behaviour is:

- no abstention on answerable questions
- abstention on unanswerable questions

## 15.8 Latency

The project reports:

- P50 latency
- mean latency
- per-item latency

## 15.9 Statistical testing

Final evaluation should include:

- paired bootstrap confidence intervals
- exact McNemar tests
- question-type breakdown
- hop-count breakdown
- failure-mode analysis
- judge-human correlation

## 15.10 RunRecord

Each evaluation run writes a `RunRecord` containing:

- run ID
- system
- split
- LLM
- KG path
- git commit
- creation time
- configuration
- item count
- metrics
- answer path

Final statistics must come from frozen RunRecords.

---

## 16. Measured results

## 16.1 Parse results

- section/heading accuracy: 97.5%
- table values exact: 11,182/11,182
- table exactness: 100%
- child chunks over limit: 0

## 16.2 Knowledge graph results

Current graph:

- 13,907 nodes
- 15,828 edges
- 328 amendment edges
- 9 superseding edges
- zero edges missing chunk provenance

## 16.3 Seed GPU smoke test

The 20-item GPU seed test contains:

- 20 items
- 18 answerable
- 2 unanswerable

| System | Strict/key-fact recall | Evidence recall | Citation support | Citation valid | P50 latency |
|---|---:|---:|---:|---:|---:|
| A0 dense | 5.56% | 66.67% | 40% | 85% | 3.395 s |
| A1 hybrid | 27.78% | 83.33% | 83.33% | 95% | 3.632 s |
| A4 agentic GraphRAG | 38.89% | 72.22% | 80% | 80% | 2.584 s |

Type breakdown for A4:

- fee lookup: 55.56%
- provision lookup: 33.33%
- exception: 50%
- amendment: 0%
- temporal comparison: 0%
- definition: 0%

Abstention:

- A4 abstained on 44.44% of answerable items
- A4 abstained on 50% of unanswerable items

The seed test is too small to support a research claim.

## 16.4 CPU Ollama smoke test

On 18 answerable items:

| Metric | A0 | A4 |
|---|---:|---:|
| Strict correctness | 38.9% | 50% |
| Key-fact recall | 38.9% | 54.6% |
| Evidence recall | 66.7% | 72.2% |
| Citation validity | 55% | 70% |

A4 improved over A0 by 11.1 percentage points, but:

- bootstrap interval was [-16.7%, 38.9%]
- McNemar P-value was 0.69
- A4 wins: 4
- A0 wins: 2

The difference was not statistically significant.

## 16.5 Retrieval-only seed results

Evidence recall by system:

| System | Evidence recall |
|---|---:|
| A0 | 66.7% |
| A1 | 83.3% |
| A2 | 72.2% |
| A3 | 72.2% |
| A4 | 72.2% |
| A5 | 77.8% |

These retrieval-only measurements do not prove final answer quality.

## 16.6 Main findings

The seed results suggest:

- hybrid retrieval gives better evidence recall
- graph routing can improve fee lookup
- the graph can lose definitions if linking fails
- amendments remain a major weakness
- temporal comparisons are difficult
- small models select wrong rows in fee tables
- small models can fail to abstain
- latency is not yet a reliable differentiator

---

## 17. Infrastructure

## 17.1 T4 spike

The T4 spike ran on:

- Colab
- Tesla T4
- 15.6 GB VRAM
- 4-bit NF4
- FP16 compute

## 17.2 Memory measurements

| Model | Peak VRAM |
|---|---:|
| Qwen2.5-1.5B | 1.54 GB |
| Qwen2.5-3B | 2.33 GB |
| Granite 3.1 8B judge | 5.57 GB |

## 17.3 Constrained JSON

Outlines was used for constrained JSON.

Results:

- 1.5B unconstrained valid JSON: 1/4
- 3B unconstrained valid JSON: 3/4
- 1.5B with Outlines: 4/4
- 3B with Outlines: 4/4

This demonstrates why constrained decoding is important for KG extraction.

## 17.4 GPU notebooks

The repository contains:

- `gpu/00_t4_spike.ipynb`
- `gpu/01_kg_extraction.ipynb`
- `gpu/02_answers.ipynb`
- `gpu/03_judge.ipynb`
- `gpu/04_demo.ipynb`

They are resumable and save partial outputs after each item.

## 17.5 Model licences

- Qwen2.5-1.5B: Apache-2.0
- Qwen2.5-3B: Qwen Research licence
- Granite 3.1 8B: Apache-2.0
- BGE-small: MIT
- NLI-DeBERTa: Apache-2.0

The 3B model is for research in this project and should be described as non-commercial where relevant.

---

## 18. Web application

## 18.1 Interface

The Gradio application is in [app/app.py](../app/app.py).

It displays:

- the answer
- route
- latency
- abstention status
- citations
- source sections
- evidence subgraph
- corpus snapshot date
- a disclaimer

## 18.2 Cached mode

Cached mode replays stored answers and needs no GPU.

```powershell
python app/app.py --cached
```

## 18.3 Live CPU mode

Live mode can use an Ollama model:

```powershell
python app/app.py --llm ollama:qwen2.5:1.5b
```

## 18.4 Live T4 mode

The app can also use a Hugging Face model in a T4 environment:

```powershell
python app/app.py --llm hf:Qwen/Qwen2.5-1.5B-Instruct --share
```

## 18.5 Deployment status

The app is working locally. It has not been deployed publicly, and the README does not contain a live website link.

The final submission will improve if it provides either:

- a deployed URL, or
- clear local setup and demo instructions

---

## 19. Testing and repository

## 19.1 Testing

The repository had:

- 69 passing tests
- parser tests
- SBP tests
- OCR/preprocessing tests
- agent tests
- evaluation tests
- scraper tests
- statistics tests
- sync tests

Example commands:

```powershell
pytest -q
ruff check src tests scripts app
```

## 19.2 Repository structure

The main areas are:

```text
app/              Gradio website
configs/          configuration files
data/             manifests, seed QA, processed metadata, private outputs
docs/             architecture and data documentation
gpu/              Colab/Kaggle notebooks
notebooks/        Phase 1 notebooks
paper/            paper draft
reports/          results and findings
scripts/          pipelines and utilities
src/              source code
tests/            test suite
```

## 19.3 Requirements

The project has:

- `pyproject.toml`
- `requirements.txt`
- optional OCR dependencies
- optional EDA dependencies
- optional GPU dependencies

---

## 20. Limitations

## 20.1 Data limitations

- the corpus is a fixed snapshot
- FBR and banks dominate the source mix
- SBP and SECP source URLs may need confirmation
- the 15–20 versus 28-document curation is unresolved
- OCR noise remains in scanned documents
- some document versions or status fields remain unknown
- SBP/SECP licences require final review

## 20.2 Knowledge graph limitations

- LLM facts are not merged
- entity canonicalisation is partial
- entity linking may miss exact provisions
- graph coverage may be inaccurate
- rule extraction cannot cover every natural-language relation

## 20.3 Retrieval limitations

- dense retrieval can miss exact identifiers
- BM25 can miss paraphrases
- table rows with similar values are hard to disambiguate
- a small 1,500-token context may omit relevant evidence

## 20.4 Model limitations

- 1.5B answers can be weak
- models can choose wrong table rows
- small models can produce unsupported numbers
- citations can be attached incorrectly
- abstention is unreliable
- the agent is mostly rule-routed rather than fully autonomous

## 20.5 Evaluation limitations

- the 20-item seed set is too small
- seed RunRecords may predate code freeze
- full dev/test results do not exist
- the judge is not calibrated against a real human-rating set
- no final human evaluation exists

## 20.6 Deployment limitations

- no public deployment
- no live URL
- cached answers may not represent unseen questions
- the app may require Ollama or a GPU for live mode

---

## 21. Future work

### Data and QA

- author 300–500 source-grounded questions
- add 10% unanswerable questions
- double review every item
- calculate Cohen's kappa
- lock the test split
- verify all SBP/SECP URLs and licence notes

### Knowledge graph

- run KG extraction on T4
- score extraction with the 30-chunk gold set
- merge LLM facts
- review top entity merges
- add hand-corrected KG for optional A6

### Experiments

- run all dev systems
- run the Granite/NLI judge
- tune only on dev data
- run A0–A7 on test
- use a 3B generator for A7
- reproduce results on a fresh T4
- run all final ablations

### Evaluation

- produce bootstrap confidence intervals
- run exact McNemar tests
- report results by question type
- report results by hop count
- perform error analysis
- perform human rating and judge calibration

### Application

- deploy on a supported platform
- add stronger streaming
- show source citations and graph clearly
- add configuration controls
- test unseen questions
- refresh cached answers from final test runs

### Paper

- verify related work
- complete the novelty search
- update the corpus section
- fill final result tables
- explain limitations
- discuss legal data constraints
- state the system is a rule-routed agent rather than a fully autonomous LLM agent

---

## 22. Final conclusion

> The project implements an end-to-end Agentic GraphRAG pipeline for Pakistani financial regulations. Phase 1 collected, verified, cleaned, OCR-processed, analysed, and normalised the data. Phase 2 implemented structured parsing, parent-child chunking, a provenance-rich knowledge graph, dense, sparse, and hybrid retrieval, graph traversal, agent routing, constrained synthesis, citation validation, seed evaluation, and a working Gradio interface.
>
> Initial seed results show that hybrid and graph-aware retrieval can improve evidence and answer quality for some questions, especially fee lookup. The 20-item experiments are not sufficient to establish statistical significance. They reveal important weaknesses in amendment, temporal, and table-row handling.
>
> The project should be presented as an implemented research prototype. The full QA benchmark, final GPU KG extraction, dev/test results, human evaluation, expanded-corpus refresh, and deployment are the remaining deliverables.

---

## 23. Viva questions and answers

## Project overview

### What is your project?

It is an Agentic GraphRAG question-answering system for Pakistani financial, tax, banking, and securities regulations.

### What does GraphRAG mean?

Retrieval-augmented generation enhanced with graph relationships, entity nodes, and provenance edges.

### What makes it agentic?

The system follows a stateful workflow that parses a question, links entities, traverses graph evidence, checks coverage, routes to fallback retrieval, synthesises an answer, and validates it.

### Is it fully autonomous?

No. It is primarily a deterministic rule-routed workflow with one LLM synthesis step and optional LLM extraction.

### Is this model training?

No. It uses pretrained models and improves retrieval, structure, routing, and grounding.

### Why not ask ChatGPT directly?

A direct LLM has no guaranteed source grounding. This system uses a fixed corpus, fixed evidence blocks, graph provenance, citation validation, and a benchmark.

### Who is the intended user?

Researchers, compliance staff, students, and users who need source-backed regulatory answers.

### Is this legal or tax advice?

No. The web app includes a disclaimer that the system is for research and does not replace professional advice.

### What is the expected result?

The expected result is a traceable answer, source citations, route information, evidence graph, and abstention where evidence is insufficient.

## Data

### How many documents are used?

There are 42 documents in the current expanded snapshot.

### How many pages and tokens?

The snapshot has 3,512 pages, 2,913 usable pages, and about 1.488 million cleaned tokens.

### What sources were used?

FBR, HBL, Meezan, SBP, and SECP.

### Were SBP and SECP scraped?

No. Both were manually downloaded because automated access was refused.

### Did you work around access refusal?

No. The project respected the refusal and documented manual download.

### Why are raw PDFs not in Git?

They are private data, can contain licensing restrictions, and may include source text that should not be republished.

### How is the data verified?

By SHA-256 hashes in `data/raw/manifest.csv`.

### What is the corpus snapshot date?

The current expanded corpus was imported and documented in November 2026.

### What are the main licence concerns?

FBR republication is limited; SECP disallows AI training; SBP/SECP source URLs need final confirmation; bank terms should be reviewed.

### How do you share data with team members?

Share the private GitHub repository for code, a private Kaggle dataset for raw PDFs, and a private bundle for GPU-ready derived data.

### Do you share API keys?

No. Keys belong in `.env`, which is ignored by Git.

## Phase 1

### What did Phase 1 include?

Collection, page triage, OCR, cleaning, metadata, deduplication, EDA, numerical scaling, reports, and notebooks.

### Why is OCR needed?

Many Finance Acts and Rules pages are scans with little or no text layer.

### How did you classify scanned pages?

By body-character count and rendered ink ratio after removing repeated headers.

### How many pages were scanned in the original snapshot?

1,165 of 2,992 pages in the 26-document snapshot.

### How did you measure OCR quality?

By comparing OCR words with vocabulary from text-layer pages.

### What cleaning steps did you apply?

Unicode normalisation, ligature and dash handling, whitespace cleanup, de-hyphenation, header and footer removal, and empty-page removal.

### Why keep near-duplicates?

They represent periods and amendments that may contain changed fees or rules.

### Why scale features?

Different document features have different units and scales.

### Which scaling is used?

Skewed features use `log1p`, `StandardScaler`, and `MinMaxScaler`.

### Is text scaled?

No. Only derived numerical document features are scaled.

### What were the major EDA findings?

FBR dominated by usable tokens, scanned pages were substantial, document sizes varied greatly, bank pages were fee-dense, and HBL schedules were near-duplicates.

### Why not use a page as a retrieval chunk?

Pages can exceed the embedder limit and may combine unrelated sections or table data.

## Parsing

### Why parent and child chunks?

Children fit the embedding model; parents provide complete context to the generator.

### What is the child limit?

Approximately 450 tokens.

### What is the parent limit?

Approximately 800 tokens.

### What is the embedder limit?

512 tokens.

### What is a MetricTuple?

A structured representation of a fee or table value with product, metric, amount, period, page, and chunk ID.

### How accurate is parsing?

Section/heading accuracy was 97.5%. Table values were 100% exact in page matching.

### Does 100% table exactness guarantee correct linking?

No. It proves copied values occur on source pages, while QA is needed to validate row and column association.

### How many units and chunks exist?

The expanded report lists 15,453 units, 5,388 parents, and 7,382 children.

### How many bank metrics exist?

11,182.

## Knowledge graph

### Which graph library is used?

NetworkX.

### How many nodes and edges exist?

13,907 nodes and 15,828 edges in the current rule KG.

### What are the node types?

Regulator, Regulation, Provision, Product, Metric, Entity, RequiredDocument, and Condition.

### What are the main relations?

`PART_OF`, `GOVERNED_BY`, `APPLIES_TO`, `REQUIRES_DOC`, `CONDITIONED_ON`, `EXCEPTED_IF`, `LIMIT_SET_TO`, `AMENDS`, and `SUPERSEDES`.

### How is graph provenance maintained?

Edges store source chunk, section, page, extractor, and confidence.

### How are rule facts extracted?

Through document structure, footnotes, table parsing, amendment language, circular parsing, and schedule periods.

### What LLM extraction remains?

The model extraction notebook exists, but GPU extraction and merging are pending.

### Is there hand-corrected graph data?

Not yet. A6 is ready for a corrected graph file if one is created.

### Why are superseded documents excluded?

They should not answer questions about the current period unless explicitly asked historically.

## Retrieval

### Which embedding model is used?

`BAAI/bge-small-en-v1.5`.

### Why this model?

It is small, CPU-efficient, MIT-licensed, and suitable for free T4 GPUs.

### Why FAISS?

It provides fast vector similarity search.

### What is dense retrieval?

Semantic search using embeddings.

### What is BM25?

Lexical keyword search using term frequency and inverse document frequency.

### Why use hybrid retrieval?

Dense search is good for semantics, while BM25 is good for exact names and numbers.

### What is reciprocal rank fusion?

A method that combines ranked lists using inverse rank, independent of incompatible raw scores.

### How does graph traversal work?

The query is linked to seed nodes, and the graph follows relevant edges for at least two hops with ranking and penalties.

### What is a hub penalty?

A penalty for highly connected nodes that are too general to help a specific question.

### How do you improve graph evidence ranking?

By combining graph traversal scores with chunk embedding similarity.

## Agent

### What is the agent workflow?

Parse, link, traverse, coverage check, fallback, fuse, synthesise, and validate.

### Does the LLM parse the question?

No. A deterministic Pydantic query parser extracts typed fields.

### Why not use an LLM for parsing?

It is more reliable and leaves the LLM's limited context and compute for synthesis.

### What is coverage routing?

A check for sufficient evidence based on terms, chunks, sections, fee values, amendments, and document requirements.

### What happens if graph evidence is insufficient?

The system falls back to dense or hybrid vector retrieval.

### What is A5?

The full graph system with routing disabled.

### What is A6?

The full system using a hand-corrected KG.

### What is A7?

The full system using a 3B generator instead of 1.5B.

## Generation

### Which main generator is used?

Qwen2.5-1.5B-Instruct.

### Which models are used for ablations?

Qwen2.5-3B-Instruct for stronger generation and extraction.

### Why use small models?

To satisfy the free-T4 and 1–3B project constraint.

### What is constrained decoding?

It forces model output to follow a JSON or other structural schema.

### Why do you use numbered block labels?

Small models copy short `[1]` labels more reliably than long chunk IDs.

### What context budget is used?

1,500 tokens.

### How many context blocks are used?

At most six blocks.

### What does citation validation do?

It checks citation scope, answer text, numbers, grounding, and unsupported claims.

### Can the validator guarantee truth?

No. It verifies structure and source overlap, not every interpretive judgement.

### What is abstention?

The model returns `INSUFFICIENT_CONTEXT` when evidence is absent.

### What are the current abstention issues?

Small models can abstain unnecessarily or fail to abstain for unanswerable questions.

## Evaluation

### Why not use accuracy alone?

Accuracy is insufficient for open-ended answers and different paraphrases.

### What metrics are used?

Key-fact recall, strict all-facts accuracy, evidence recall, citation validity, citation support, abstention, and latency.

### What is key-fact recall?

The proportion of required facts found in the answer.

### What is strict correctness?

All required facts must be present.

### What is evidence recall?

The proportion of gold evidence found in the context sent to the generator.

### What is citation support?

The proportion of citations that contain key facts or gold evidence.

### What statistical tests are used?

Paired bootstrap confidence intervals and exact McNemar tests.

### What was the 20-item GPU seed result?

A0: 5.56%, A1: 27.78%, A4: 38.89% strict correctness.

### Which A4 evidence result is measured?

72.22% evidence recall in the GPU seed.

### Did A4 significantly beat A0?

No. A0 versus A4 CPU results were not statistically significant.

### Why should seed results not be final?

There are only 20 items, the data were smoke-tested, and the RunRecords may predate the final frozen code.

## T4 and deployment

### Did you run on a T4?

Yes. The T4 spike and seed answer runs were executed on a free T4.

### What is peak VRAM for 1.5B?

1.54 GB.

### What is peak VRAM for 3B?

2.33 GB.

### What is peak VRAM for the 8B judge?

5.57 GB.

### What precision is used?

4-bit NF4 weights with FP16 compute.

### Why fp16 instead of bf16?

The T4 does not have native bf16 tensor cores.

### Is the app working?

Yes. Cached and live application code exists, and local HTTP 200 testing succeeded.

### Is it publicly deployed?

No. Public deployment is pending.

### How does the cached app work?

It replays precomputed answers without GPU inference.

### How does live inference work?

It can use Ollama locally or a Hugging Face model on a GPU environment.

## Results and limitations

### What is the main positive result?

The system can provide grounded answers, show evidence, and demonstrate improved hybrid retrieval and fee lookup in smoke tests.

### What are the main failures?

Wrong fee-row selection, amendments, temporal comparisons, weak entity linking, over-abstention or under-abstention.

### What are the current incomplete items?

Full benchmark, KG extraction merge, dev/test runs, judge results, human evaluation, expanded Phase 1 refresh, final paper, and deployment.

### What should improve the graph system?

Better entity linking, KG extraction, corrected graph facts, fee-row disambiguation, amendment models, reranking, and larger judge or generator models.

### What are the ethics or legal limitations?

Answers are not professional advice. Regulatory and bank sources may be restricted or outdated.

### What is the project contribution?

A Pakistani regulatory corpus, structured graph, Agentic RAG architecture, small-model constrained synthesis, provenance and citation validation, and reproducible evaluation framework.

---

## 24. Quick viva notes

### 30-second project summary

> It is an Agentic GraphRAG system for Pakistani financial regulations. It cleans 42 PDFs, OCR-processes scans, creates parent-child chunks and a knowledge graph, retrieves evidence with FAISS, BM25, and graph traversal, and uses a small Qwen model to answer questions with citations.

### 30-second Phase 1 summary

> Phase 1 collected and verified the documents, triaged text and scanned pages, ran OCR, cleaned text, removed headers and duplicates, ran EDA, scaled numerical features, and documented findings in notebooks and reports.

### 30-second Phase 2 summary

> Phase 2 parses document structure and tables, constructs a provenance-rich graph, retrieves evidence, routes based on graph coverage, fuses context, synthesises with a 1.5B model, and validates citations and numbers.

### 30-second result summary

> The seed run shows A4 outperformed A0 numerically, but not statistically significantly. The graph is promising for fee lookup, but amendments and temporal comparisons remain weak. The full benchmark is pending.

### If asked about completion percentage

> The core implementation is substantially complete, but the final validation, benchmark, paper, and deployment work remains. For oral explanation, call the system an implemented prototype and do not claim a complete final experiment.

### If asked to demonstrate

Prepare these questions:

1. What does HBL charge to deliver a cheque book by courier?
2. Did the L/C amendment charge change between January-June and July-December 2026?
3. What is the HBL L/C amendment charge?
4. Ask an out-of-corpus question to demonstrate abstention.
5. Ask a question using Section 149 to demonstrate section parsing.
6. Ask an amendment question to demonstrate the known limitation.

Useful demo command:

```powershell
python app/app.py --cached
```

Open the local link, choose one of the cached examples, and explain:

- the answer
- route
- source
- graph
- latency
- cached versus live mode

### If asked for honest future work

> The next steps are to author a large QA benchmark, run full KG extraction and dev/test systems, use human and judge evaluation, refresh the 42-document Phase 1 report, complete the paper, and deploy the app.
