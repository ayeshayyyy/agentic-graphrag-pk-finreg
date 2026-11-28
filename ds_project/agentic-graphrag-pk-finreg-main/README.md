# Agentic GraphRAG for Pakistani Financial Regulations

Multi-hop QA and compliance analysis over SBP, SECP and FBR regulations, built for free T4 GPUs with 1-3B open models. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

# Setup

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

# Collecting documents

```
python -m ingest.scrape --source all --dry-run   # list what would be fetched
python -m ingest.scrape --source all             # FBR, HBL, Meezan
python -m ingest.scrape --manual-import          # SBP, SECP: see docs/manual_download.md
python -m ingest.scrape --verify                 # re-check every file against the manifest
```

Reruns skip finished files. See [docs/data_sources.md](docs/data_sources.md) for what each site allows.

Raw PDFs are not in git. The record of every document is `data/raw/manifest.csv`.

# Dataset

The current local corpus snapshot has **42 PDFs**, 3,512 pages, 2,913 usable pages, and about 1.49M
cleaned tokens. The SBP and SECP PDFs were manually imported on 2026-11-17; some of their source URLs and
version metadata still need confirmation. The final corpus list is also under review (see
[docs/corpus.md](docs/corpus.md)).

| Regulator | Publisher | Documents | Pages | Usable pages | Cleaned tokens |
|---|---|---:|---:|---:|---:|
| BANK | HBL (20), Meezan Bank (1) | 21 | 318 | 318 | 272,944 |
| FBR | Federal Board of Revenue | 5 | 2,674 | 2,077 | 997,944 |
| SBP | State Bank of Pakistan | 14 | 223 | 222 | 102,334 |
| SECP | Securities and Exchange Commission of Pakistan | 2 | 297 | 296 | 115,165 |
| **Total** | | **42** | **3,512** | **2,913** | **1,488,387** |

- **Sources and terms of use:** [docs/data_sources.md](docs/data_sources.md). FBR text may not be republished.
  SECP declares `ai-train=no`; SECP text is retrieval-only and must not be used for training. Check
  [docs/manual_download.md](docs/manual_download.md) for the manual-import and source-verification status.
- **Per-document record:** `data/raw/manifest.csv` (URL, sha256, retrieval date) and
  `data/processed/documents.csv` (cleaned metadata and page/token counts). Raw PDFs and full extracted text are
  not committed.

# Data access

- **Raw PDFs:** Kaggle dataset [ayeshayyyyyy/ds-dataset-p](https://www.kaggle.com/datasets/ayeshayyyyyy/ds-dataset-p). Ask the repo owner for access if it is private. Download with the Kaggle CLI:
  ```
  kaggle datasets download -d ayeshayyyyyy/ds-dataset-p -p data/raw --unzip
  ```
- Put the files under `data/raw/` using paths in `manifest.csv` (including `bank/`, `fbr/`, `sbp/`, and
  `secp/`) and check them with `python -m ingest.scrape --verify`.
- Or re-collect the public sources with `python -m ingest.scrape --source all`. Files that changed upstream will fail the hash check.
- SBP and SECP must be downloaded manually; do not automate access. Use `data/inbox/inbox.csv` and
  `python -m ingest.scrape --manual-import` as described in [docs/manual_download.md](docs/manual_download.md).
- **Processed data in git:** `data/processed/triage.csv` (per page), `documents.csv`, `doc_features_raw.csv`, `doc_features.csv` (per document). Text outputs (`pages.jsonl`, `text/`, `ocr/`) are rebuilt locally.

# Pipeline

```
python -m ingest.scrape --verify     # verify all 42 PDFs against the manifest
python -m ingest.triage              # data/processed/triage.csv: text / scanned / blank per page
python -m ingest.ocr --workers 6     # Tesseract on scanned pages, cached in data/processed/ocr/
python -m ingest.clean               # pages.jsonl + documents.csv
```

Then run the notebooks in order: `01_data_cleaning` → `02_eda` → `03_preprocessing`. Every step caches its output, so reruns are fast.
See [reports/phase1_findings.md](reports/phase1_findings.md) for the refreshed 42-document dataset profile and Phase 1 findings.

## Parsing, KG, index (CPU)

```
bash scripts/rebuild_all.sh          # all of the below, in order, then the GPU bundle
python -m ingest.parse               # units / parent+child chunks / bank MetricTuples -> data/processed/
python -m kg.build                   # rule KG (+ LLM facts from data/kg/llm_extractions.jsonl) -> data/kg/kg.json
python -m retrieval.index build      # bge-small embeddings of child chunks -> data/index/
```

- Statutes are split into schedule / chapter / part > section > sub-section, with footnotes kept as amendment history. Bank schedules are read from the PDF tables, keeping the heading path and column header attached to every value. Reports: `reports/parse_report.json`, `reports/parse_accuracy.md`, `reports/metric_exactness.json`.
- KG ontology: [docs/ontology.md](docs/ontology.md). Stats: `reports/kg_stats.json`.

## Systems and evaluation

```
python -m evaluation.evaluate --system A4 --split seed --llm ollama:qwen2.5:1.5b   # CPU smoke test
python -m evaluation.evaluate --system A0 --split dev --retrieval-only            # evidence recall, no LLM
python -m evaluation.stats --a data/runs/A0_... --b data/runs/A4_...              # bootstrap CI + McNemar
```

A0 dense RAG · A1 BM25+dense · A2 graph only · A3 no table metrics · A4 full agentic GraphRAG · A5 no routing · A6 hand-corrected KG · A7 A4 with the 3B generator. All systems share chunks, generator, token budget, citation prompt and the `Answer` contract. Each run writes a `RunRecord` to `data/runs/<run_id>/run.json`.

## GPU jobs

Everything that runs an LLM is a Colab/Kaggle notebook in [gpu/](gpu/README.md), fed by a private bundle (`python scripts/make_gpu_bundle.py`).

## Demo and local deployment

No public hosted URL is deployed atm; the Gradio web app ([app/app.py](app/app.py)) runs locally at `http://127.0.0.1:7860` (or with `--share` on Colab/Kaggle).

1. **Cached mode (no GPU or LLM server needed):**
   Populate `data/demo/cached_answers.jsonl` from evaluation run directories (already generated for `A4` and `A5` test runs), then launch:
   ```bash
   python scripts/cache_demo_answers.py data/runs/A4_test_hf-Qwen-Qwen2.5-1.5B-Instruct data/runs/A5_test_hf-Qwen-Qwen2.5-1.5B-Instruct
   PYTHONPATH=src python app/app.py --cached --port 7860
   ```
   Open `http://127.0.0.1:7860`.
2. **Live mode on CPU (Ollama):**
   Install Ollama, pull the 1.5B model, ensure `ollama serve` is running, and launch:
   ```bash
   ollama pull qwen2.5:1.5b
   HF_HUB_OFFLINE=1 PYTHONPATH=src python app/app.py --system A4 --llm ollama:qwen2.5:1.5b --port 7860
   ```
3. **Live mode on GPU (Colab / Kaggle T4, with public share link):**
   Run `gpu/04_demo.ipynb` or launch directly with:
   ```bash
   PYTHONPATH=src python app/app.py --system A4 --llm hf:Qwen/Qwen2.5-1.5B-Instruct --share
   ```

## Generating evaluation plots and tables (CPU)

```bash
python scripts/plot_eval.py
PYTHONPATH=src python -m evaluation.stats --a data/runs/A0_test_hf-Qwen-Qwen2.5-1.5B-Instruct --b data/runs/A5_test_hf-Qwen-Qwen2.5-1.5B-Instruct
```

# Pipeline design & model choices

- **Ingestion & chunking (`src/ingest/`):** Statutes are parsed into `schedule / chapter / part > section > sub-section` units, preserving amendment footnotes; bank Schedules of Bank Charges (SOBCs) are parsed from PDF tables into structured `MetricTuple` records with heading paths and column headers. Parent chunks (up to 800 tokens) are passed to the generator, while child chunks (at most 450 `BAAI/bge-small-en-v1.5` tokens) are indexed so nothing is truncated by the 512-token embedder limit.
- **Embeddings & vector store (`src/retrieval/`):** `BAAI/bge-small-en-v1.5` embeddings indexed in **FAISS** (`data/index/`), paired with **BM25** (`rank_bm25`) via reciprocal rank fusion for hybrid retrieval.
- **Knowledge graph (`src/kg/`):** A provenance-tracked NetworkX KG (`docs/ontology.md`) with **13,907 nodes** and **15,828 edges** built by `src/kg/build.py` (modeling `Regulator`, `Regulation`, `Provision`, `Product`, `Metric`, `Entity`, `Condition`, and `RequiredDocument` with `AMENDS` / `SUPERSEDES` edges and period status).
- **Agentic flow (`src/agents/flow.py`):** Implemented with **LangGraph** (`parse → link → traverse → coverage → fuse → synthesize`). Query parsing and entity linking use deterministic rules, aliases, and node-embedding similarity (no extra LLM call). Graph traversal runs 2-hop best-first search with a hub penalty, skipping superseded schedules unless a period is requested. A coverage check routes to hybrid vector fallback when gaps remain (`A4`), whereas `A5` runs graph + hybrid unconditionally. Evidence is packed into at most `MAX_BLOCKS = 6` blocks (`CONTEXT_BUDGET = 1500` tokens in `src/agents/answer.py`).
- **LLM choice:** Open-weight **`Qwen/Qwen2.5-1.5B-Instruct`** (4-bit NF4 via `bitsandbytes` on free T4 GPUs, or via Ollama locally) was chosen to fit within a strict 1–3B / single-T4 VRAM budget with no paid APIs.

# Prompts and fine-tuning

- **Synthesis & citation prompt (`src/agents/answer.py`):** Uses numbered blocks `[1]`..`[6]` instead of raw chunk IDs (since 1.5B models cannot reliably copy long IDs like `hbl-614f617c3c2f-c00134`), instructs the model to answer in 1–4 sentences using **only** the numbered blocks, end every sentence with `[block_number]`, copy numbers/rates/fees verbatim, or reply exactly `INSUFFICIENT_CONTEXT` when no block answers the question. A code validator checks citation validity, number preservation, and `>= 60%` content-word grounding overlap (`GROUNDING_MIN = 0.6`), allowing one retry with an explicit error-feedback prompt before replacing `[1]` labels with `[chunk_id]`.
- **KG extraction prompt (`src/kg/llm_extract.py`):** Designed for constrained JSON decoding (`Outlines` + Pydantic `Extraction` schema) with 0-shot and 3-shot regulatory examples (`FEW_SHOT`), requiring verbatim chunk-level `evidence` quotes. *(Omitted from the final `test` KG build due to GPU time constraints.)*
- **Fine-tuning:** **No fine-tuning was performed.** All systems use zero-shot 4-bit inference on pre-trained `Qwen/Qwen2.5-1.5B-Instruct`. In addition, SECP's `robots.txt` specifies `ai-train=no`, so SECP documents are strictly retrieval-only.

# Comparison and Analysis
For analysis we analysed:
## Models compared:
* Qwen2.5-1.5B-Instruct
* Qwen2.5-3B-Instruct
## Prompting Strategies:
* Zero-shot (0 examples in the prompt)
* Three-shot (3 examples in the prompt)

So in total, 4 configurations compared (2x2)
1. Qwen2.5-1.5B-Instruct, 0-shot
1. Qwen2.5-1.5B-Instruct, 3-shot
1. Qwen2.5-3B-Instruct, 0-shot
1. Qwen2.5-3B-Instruct, 3-shot

## Metrics compared:

* json_ok — fraction of outputs that parsed as valid structured JSON (reliability)
* facts_per_chunk — average number of facts extracted per chunk (yield)
* evidence_drop_rate — fraction of candidate facts discarded for lacking supporting evidence in the source text (precision / hallucination proxy)
* sec_per_chunk — average generation time per chunk (speed/cost)

## Results:

Fortunately, all models returned a perfect 1.0 json_ok score so all were reliable. However, Qwen2.5-3B-Instruct at 3-shot was the clear winner across every metric that matters for this task. It had the lowest evidence_drop_rate (1.9% vs 1.5B's 8.8%), meaning nearly every result was found in the source text with only 1.5% not found. It was also the fastest (25.2s/chunk). We also ran a spot check of the actual model outputs to confirm these results. 1.5B's higher raw yield (3.1 vs 1.7 facts/chunk) turned out to be driven by high per-chunk variance — strong on some chunks, silent on others — rather than genuinely higher recall, which is a worse failure mode for a knowledge graph than a smaller, more consistent yield. 

## Failures & Improvments:
Zero shot was poor on both models (50% precision), showing extraction is highly dependent on number of examples given rather than the prompt itself. Ways to improve might include diversifying the 3shot examples, adding a seconc extraction pass and running a larger chunk size. (We currently measured at 6, but this was a limitation of the hardware cache size rather than most efficient option).

# Final evaluation (`test` split, `n = 295`)

Systems `A0`–`A5` were evaluated on the locked **295-item `test` set** (`265` answerable, `30` unanswerable) using 4-bit `Qwen/Qwen2.5-1.5B-Instruct` on Kaggle/Colab T4 GPUs (`data/runs/A*_test_hf-Qwen-Qwen2.5-1.5B-Instruct/`, `reports/eval_summary.csv`). Due to GPU time limits, `01_kg_extraction.ipynb`, `03_judge.ipynb` (8B faithfulness judge), `A6`, and `A7` were not completed in this submission.

| System | `kf_all` | Key-fact recall | Evidence recall | Citation support | Citation valid | Abstain Acc | Unans. Prec | Unans. Rec | Unans. F1 | p50 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A0** Dense RAG | 0.1434 | 0.2300 | 0.3752 | 0.3929 | 0.6712 | **0.8881** | **0.4348** | **0.3333** | **0.3774** | 8,618 |
| **A1** Hybrid (BM25+Dense) | 0.1962 | **0.2941** | 0.4456 | **0.4963** | 0.6847 | 0.8746 | 0.2667 | 0.1333 | 0.1778 | 8,829 |
| **A2** Graph only | 0.1094 | 0.1708 | 0.2075 | 0.2576 | 0.6441 | 0.8305 | 0.2059 | 0.2333 | 0.2187 | 7,795 |
| **A3** No table metrics | 0.1698 | 0.2563 | 0.3978 | 0.4006 | 0.6373 | 0.8508 | 0.2500 | 0.2333 | 0.2414 | 9,111 |
| **A4** Full routed GraphRAG | 0.1660 | 0.2558 | 0.3959 | 0.4242 | 0.6678 | 0.8271 | 0.2000 | 0.2333 | 0.2154 | **7,747** |
| **A5** Unconditional Graph+Hybrid | **0.2000** | 0.2866 | **0.4563** | 0.4748 | **0.7017** | 0.8475 | 0.2581 | 0.2667 | 0.2623 | 8,016 |

- **Note on regression metrics (RMSE and $R^2$):** RMSE and $R^2$ apply to continuous numeric regression targets, not multi-hop QA or abstention classification; standard QA/retrieval (`kf_all`, `key_fact_recall`, `evidence_recall`, `citation_support`) and abstention classification (`Accuracy`, `Precision`, `Recall`, `F1`, confusion matrices) are reported instead.
- **Generated evaluation plots (`reports/figures/`):**
  - Overall metrics: `reports/figures/eval_overall_metrics.png`
  - Abstention confusion matrices: `reports/figures/eval_abstention_confusion_matrices.png`
  - Hop-count breakdown (1/2/3 hops): `reports/figures/eval_by_hops.png`
  - Question-type heatmap: `reports/figures/eval_by_type_heatmap.png`
  - Failure-mode breakdown: `reports/figures/eval_failure_modes.png`

# Failure analysis & how failures can be improved

Across `A0`–`A5` (`evaluation.stats`), the main failure modes on the 295 `test` items are:
- **`retrieval_miss` (`120`–`143` items) & `retrieval_miss_abstained` (`9`–`18`):** The required statutory section or table row was not among the top retrieved blocks.
- **`wrong_or_partial_value` (`47`–`64`):** The 1.5B generator retrieved the right context but omitted one of several required key facts or misread dense multi-hop tables.
- **`hallucinated_on_unanswerable` (`20`–`26`):** The generator answered unanswerable queries instead of outputting `INSUFFICIENT_CONTEXT`.
- **`abstained_wrongly` (`2`–`10`):** More frequent in graph-routed `A4` (`10`) than `A1` (`2`) when graph traversal alone returned incomplete context.

**Concrete improvements:**
1. **Always include hybrid fallback (`A5` over `A4`):** `A5` outperformed `A4` (`+0.0340` `kf_all`, paired bootstrap `p = 0.0110`), showing that `A4`'s deterministic coverage check should be softened or replaced so hybrid retrieval is not skipped prematurely.
2. **Merge GPU LLM KG extractions (`01_kg_extraction.ipynb`):** Adding `APPLIES_TO`, `REQUIRES_DOC`, `CONDITIONED_ON`, and `EXCEPTED_IF` edges from chunks will strengthen non-table statutory queries (`cross_document`, `required_documents`, `exception`).
3. **Use a 3B+ generator (`A7`) for 3-hop queries:** All 1.5B systems scored `0.0000` `kf_all` on 3-hop questions (`n = 22`).
4. **Run the 8B faithfulness judge (`03_judge.ipynb`):** Adds claim-level hallucination verification independent of the Qwen generator family.

# Conclusion

We built a complete, reproducible, zero-paid-API Agentic GraphRAG pipeline and a 420-item multi-hop compliance QA benchmark over 42 Pakistani financial regulation PDFs (FBR, SBP, SECP, HBL, Meezan Bank), backed by a working Gradio web app (`app/app.py`) with interactive evidence-subgraph visualization. On the locked 295-item `test` set at 1.5B parameters, **unconditional Graph + Hybrid (`A5`) achieved the highest strict accuracy (`kf_all = 0.2000`), evidence recall (`0.4563`), and valid citation rate (`0.7017`)**, significantly beating rule-routed `A4` (`p = 0.0110`) and dense-only `A0` (`0.1434`), while doubling unanswerable abstention compared to hybrid RAG `A1` (`0.2667` vs `0.1333`). In practice, this shows that combining a provenance-tracked regulatory KG with hybrid retrieval improves grounding, amendment tracking (`0.8023` evidence recall), and fee lookup (`0.7568` evidence recall) on free T4 GPUs, while highlighting that 3-hop synthesis and unanswerable abstention remain the key bottlenecks for 1.5B models.

# Cleaning summary

Current metadata snapshot (42 documents):

- **Page triage:** 3,512 pages total; 1,175 classified as scanned and 70 empty after cleaning. Scans are found by body characters after header removal plus a rendered ink check.
- **OCR:** all 1,175 scanned pages have OCR output. Each OCR page is scored by the share of words found in the text-layer vocabulary; 599 are flagged as low quality and excluded, leaving 2,913 usable pages across the corpus.
- **Text normalisation:** Unicode NFKC, ligatures, quotes and dashes, whitespace, de-hyphenation across lines.
- **Header/footer removal:** repeated lines and page numbers removed during cleaning; per-document counts are in `data/processed/documents.csv`.
- **Metadata:** `doc_type` normalised and `year` derived where possible; some version dates and source URLs still need verification.
- **Duplicates:** exact and near-duplicate checks are recorded in `data/processed/documents.csv`; near-duplicate schedules are flagged, not removed, to preserve period comparisons.
- **Scaling:** per-document numeric features are log1p-transformed when skewed, then standardised and min-max scaled (`doc_features.csv`). Text is not scaled.

# Key findings

The detailed findings and figures in [reports/phase1_findings.md](reports/phase1_findings.md) have been refreshed for the 42-document corpus snapshot (with `02_eda.ipynb` and `03_preprocessing.ipynb` re-executed).

1. The current corpus spans BANK, FBR, SBP, and SECP; FBR remains the largest by usable tokens (about 67%).
2. SBP and SECP together contribute 16 documents. SECP text is retrieval-only; source URLs and version details need confirmation.
3. Page-level and parse outputs are not interchangeable: the current parse report covers 15,453 units, 5,388 parents, and 7,382 child chunks (maximum child length 447 tokenizer tokens).
4. The rule KG contains 13,907 nodes and 15,828 edges, with no edges lacking chunk provenance; LLM extractions have not yet been merged.
5. These are corpus/build checks, not benchmark results. The 20-item seed runs are smoke tests only; use the authored dev/test sets for claims about system performance.

# Running the notebooks

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/pip install -e .
winget install UB-Mannheim.TesseractOCR     # only needed to redo OCR
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning.ipynb notebooks/02_eda.ipynb notebooks/03_preprocessing.ipynb
```

The notebooks need the pipeline outputs above (`data/processed/pages.jsonl`). They save figures to `reports/figures/` and the scaled features to `data/processed/doc_features.csv`. Committed notebooks already include their outputs.