# Viva Guide: Pakistani Financial Regulations GraphRAG

## 1-minute introduction

> My project answers questions about Pakistani financial regulations and bank fees. The documents come from FBR, SBP, SECP, HBL, and Meezan Bank.
>
> The system does more than send text to an LLM. It cleans and parses PDFs, searches their text, builds a knowledge graph of regulations and relationships, and retrieves evidence. A small language model writes an answer from that evidence. The system then checks its citations and numbers.
>
> The current corpus contains 42 documents, 3,512 pages, and about 1.49 million cleaned tokens. The main pipeline and local Gradio demo are implemented. The seed results are promising but small, so they do not prove that GraphRAG is better overall. Full benchmark and final test experiments remain to be done.

## What problem does it solve?

Regulations are spread across different PDFs. Some are scanned, some contain tables, and some change over time. Finding an answer may require checking a section, an amendment, or two fee schedules.

The project aims to return an answer with evidence, rather than asking an LLM to answer from memory.

## Phase 1: prepare the data

### What I did

1. Collected and recorded PDF documents in a manifest.
2. Checked document hashes to verify files.
3. Identified pages that were text, scanned, or blank.
4. Used OCR for scanned pages and flagged low-quality OCR.
5. Cleaned text: fixed characters and spacing, joined broken words, and removed repeated headers and page numbers.
6. Recorded document information and flagged duplicates and similar versions.
7. Explored the corpus with notebooks, charts, and numerical summaries.
8. Scaled numerical document features. Text itself was not scaled.

### Corpus snapshot

| Source | Documents |
|---|---:|
| HBL and Meezan Bank | 21 |
| FBR | 5 |
| SBP | 14 |
| SECP | 2 |
| **Total** | **42** |

The corpus has 3,512 pages, 2,913 usable pages, and about 1.49 million cleaned tokens.

SBP and SECP documents were downloaded manually because automated access was refused. SECP text is retrieval-only and must not be used for model training. Raw PDFs and extracted text are kept out of Git.

### Main Phase 1 lessons

- Many pages were scans, so normal PDF text extraction was not enough.
- OCR quality varied; poor pages need to be identified instead of blindly trusted.
- Fee schedules are similar across periods, but the differences are important, so similar versions should not simply be deleted.
- A whole PDF page can be too long or mix unrelated content. The system needs smaller, meaningful chunks.

## Phase 2: build the question-answering system

### Pipeline

```text
PDFs -> clean/OCR -> parse -> chunks and graph -> retrieve evidence
     -> check evidence -> generate answer -> validate citations -> show in web app
```

### Main components

| Part | What it does |
|---|---|
| Parser | Finds regulation sections and extracts bank table values |
| Chunking | Makes child chunks up to 450 tokens and parent chunks up to 800 tokens |
| Embeddings | BGE-small represents text for semantic search |
| Vector search | FAISS finds semantically similar chunks |
| Keyword search | BM25 finds exact terms, section numbers, and codes |
| Hybrid search | Combines FAISS and BM25 rankings |
| Knowledge graph | Connects regulators, documents, sections, products, fees, and amendments |
| Agent flow | Parses a question, searches the graph, checks evidence, then uses search fallback if needed |
| LLM | Qwen2.5-1.5B writes an answer from the selected evidence |
| Validator | Checks that citations are in context and answer numbers are supported |
| Website | Gradio shows the answer, sources, route, and evidence graph |

### Why a graph and search together?

Vector search is useful for finding related text. A graph represents relationships such as:

- a section belongs to a regulation
- a circular amends a regulation
- a later document supersedes an older one
- a product has a fee or limit

Using both can help with questions that need links across sections or versions. The graph currently has 13,907 nodes and 15,828 edges. Its facts are rule-extracted; LLM-extracted graph facts have not yet been merged.

### What happens when someone asks a question?

1. The system detects names, document hints, section numbers, dates, and question type.
2. It links relevant terms to graph nodes.
3. It follows relevant graph relationships, up to two hops.
4. It checks whether the evidence looks complete.
5. If evidence is missing, it falls back to vector or hybrid search.
6. It gives the model a maximum of 1,500 tokens of evidence.
7. The model answers with citations or says `INSUFFICIENT_CONTEXT`.
8. Code checks the citations, numbers, and grounding before returning the result.

The agent is mostly a controlled workflow; it is not an unlimited autonomous agent.

## Experiments and results so far

The 20-question seed set is a **smoke test**, not a final benchmark. It has 18 answerable and 2 unanswerable questions.

| System | Description | Strict key-fact score | Evidence recall |
|---|---|---:|---:|
| A0 | Dense FAISS search | 5.56% | 66.67% |
| A1 | BM25 + dense search | 27.78% | 83.33% |
| A4 | Full routed GraphRAG | 38.89% | 72.22% |

Other implemented configurations include graph-only (A2), graph without table metrics (A3), no routing (A5), corrected graph (A6), and a 3B model (A7). Not all have final answer-quality results.

Parsing checks found 39/40 correct section labels (97.5%) in the sampled pages. All 11,182 extracted table values matched values on their source pages. This checks value copying, not every row/header association.

The CPU A0-versus-A4 comparison showed a numerical improvement for A4, but it was **not statistically significant** (McNemar p = 0.69; confidence interval included zero). Do not claim that GraphRAG has proven superiority.

## What works, what is unfinished?

### Implemented

- Data cleaning, OCR and notebooks
- PDF structure and bank-table parsing
- Parent/child chunking
- Rule-based knowledge graph
- Dense, BM25 and hybrid retrieval
- Graph traversal and fallback routing
- Citation validation
- Evaluation code and seed runs
- Local Gradio demo
- 69 passing tests were recorded in the project handoff

### Still incomplete

- Full 300–500-question, double-reviewed benchmark
- LLM knowledge-graph extraction run and merge
- Full dev/test experiments and judge evaluation
- Human evaluation
- Final refreshed Phase 1 report for all 42 documents
- Public website deployment
- Final licence and source-metadata review

## Limitations and improvements

Current issues include:

- The small seed set is not enough for strong conclusions.
- The model can choose the wrong fee row when values are similar.
- Amendment and date-comparison questions are difficult.
- Entity linking can miss the correct section.
- The small model sometimes answers when it should abstain, or abstains when it should answer.
- OCR can introduce errors.

To improve the project, I would expand and review the QA set, improve table-row and amendment retrieval, merge reviewed graph extraction, tune on a dev set, then run a locked test set. I would also deploy the app and refresh the corpus analysis.

## Prompts, configuration, and API keys

Prompts and settings are in the repository:

- `src/agents/answer.py`: answer prompt, context packing, and citation checks
- `src/agents/flow.py`: A0–A7 systems and routing settings
- `src/retrieval/index.py`: embeddings, FAISS, BM25, and hybrid search
- `src/llm/backends.py`: Hugging Face, Ollama, and test backends
- `gpu/`: GPU notebooks

The default public-model and local-Ollama workflows do not require a paid API key. `.env` is ignored by Git. There is currently no `.env.example`, and the code does not automatically load `.env`; do not claim otherwise. Never commit a real token or key.

## Demo

Cached demo:

```powershell
python app/app.py --cached
```

Live local Ollama demo:

```powershell
python app/app.py --llm ollama:qwen2.5:1.5b
```

The app runs locally; it is not publicly deployed.

## Common viva questions

**Is this model training?**

No. It uses pretrained LLMs. The project work is in data processing, retrieval, graph construction, routing, and evaluation.

**Why use an LLM with a knowledge graph?**

The graph represents relationships; the LLM turns retrieved evidence into a readable answer. Search provides relevant text, and the graph helps with links and amendments.

**Why use both BM25 and embeddings?**

BM25 is good for exact words and section codes. Embeddings are good for meaning and paraphrases. Hybrid retrieval uses both.

**How do you reduce hallucinations?**

The model must answer from a small evidence context. Code checks citation IDs, numbers, and word overlap. This reduces errors but cannot guarantee every interpretation is correct.

**What is your strongest result?**

The parsing checks: 97.5% heading/section correctness in the sample and 11,182/11,182 table values found on their source pages. The end-to-end seed results are preliminary.

**Did A4 beat the baseline?**

It scored higher than A0 in the small seed comparison, but the difference was not statistically significant. A1 had better evidence recall in the GPU seed run.

**What is the biggest weakness?**

Wrong row selection in similar fee tables, followed by amendment and temporal questions.

**Is the app online?**

No. It runs locally and has cached and live modes, but there is no public deployment link.

## Closing statement

> I built a working prototype that combines document processing, graph and vector retrieval, a small LLM, and citation checks for Pakistani financial regulations. The parsing and system components are implemented, and seed tests show the pipeline runs. The results are still preliminary: a larger reviewed benchmark, full experiments, and public deployment are the main remaining steps.

## Short answers to the Phase 2 requirements

**Pipeline design:** I use Qwen2.5-1.5B to answer questions, BGE-small embeddings with FAISS for semantic search, and BM25 for exact terms. Documents are split into child chunks of up to 450 tokens, linked to parent chunks of up to 800 tokens. A graph-aware workflow retrieves and checks evidence, then the model answers using a 1,500-token context. Code validates citations and numbers.

**Experiments:** I compared dense retrieval (A0), hybrid BM25+dense (A1), and full GraphRAG (A4) on the same 20-question seed set. A retrieval-only comparison also covered A0–A5. A T4 test compared 1.5B, 3B, and 8B model memory, and tested constrained JSON. Full test-set, prompt-version, and chunk-size comparisons are not yet done.

**Evaluation:** On the 20-question GPU seed, strict key-fact scores were A0 5.56%, A1 27.78%, and A4 38.89%; evidence recall was 66.67%, 83.33%, and 72.22%. A1 had the strongest evidence recall. These are preliminary results, not proof that one system is generally best; the seed set is small.

**Limitations:** The system can select the wrong fee row, miss amendments or period changes, and fail to link a question to the right section. The small model may also answer when it should abstain. A larger reviewed benchmark, improved table and amendment retrieval, and full dev/test evaluation are needed.

**Prompts and configs:** The answer prompt and citation checks are in `src/agents/answer.py`; system settings are in `src/agents/flow.py`; retrieval and embedding settings are in `src/retrieval/index.py`; model backends are in `src/llm/backends.py`. GPU notebooks are in `gpu/`. The default setup needs no paid API key. `.env` is ignored, but `.env.example` is not currently included.
