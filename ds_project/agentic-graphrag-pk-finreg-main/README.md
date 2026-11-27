# Agentic GraphRAG for Pakistani Financial Regulations

Multi-hop QA and compliance analysis over SBP, SECP and FBR regulations, built for free T4 GPUs with 1-3B open models. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Setup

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

## Collecting documents

```
python -m ingest.scrape --source all --dry-run   # list what would be fetched
python -m ingest.scrape --source all             # FBR, HBL, Meezan
python -m ingest.scrape --manual-import          # SBP, SECP: see docs/manual_download.md
python -m ingest.scrape --verify                 # re-check every file against the manifest
```

Reruns skip finished files. See [docs/data_sources.md](docs/data_sources.md) for what each site allows.

Raw PDFs are not in git. The record of every document is `data/raw/manifest.csv`.

## Dataset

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

## Data access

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

## Pipeline

```
python -m ingest.scrape --verify     # verify all 42 PDFs against the manifest
python -m ingest.triage              # data/processed/triage.csv: text / scanned / blank per page
python -m ingest.ocr --workers 6     # Tesseract on scanned pages, cached in data/processed/ocr/
python -m ingest.clean               # pages.jsonl + documents.csv
```

Then run the notebooks in order: `01_data_cleaning` → `02_eda` → `03_preprocessing`. Every step caches its output, so reruns are fast.
See [reports/phase1_findings.md](reports/phase1_findings.md) for the refreshed 42-document dataset profile and Phase 1 findings.

### Parsing, KG, index (CPU)

```
bash scripts/rebuild_all.sh          # all of the below, in order, then the GPU bundle
python -m ingest.parse               # units / parent+child chunks / bank MetricTuples -> data/processed/
python -m kg.build                   # rule KG (+ LLM facts from data/kg/llm_extractions.jsonl) -> data/kg/kg.json
python -m retrieval.index build      # bge-small embeddings of child chunks -> data/index/
```

- Statutes are split into schedule / chapter / part > section > sub-section, with footnotes kept as amendment history. Bank schedules are read from the PDF tables, keeping the heading path and column header attached to every value. Reports: `reports/parse_report.json`, `reports/parse_accuracy.md`, `reports/metric_exactness.json`.
- KG ontology: [docs/ontology.md](docs/ontology.md). Stats: `reports/kg_stats.json`.

### Systems and evaluation

```
python -m evaluation.evaluate --system A4 --split seed --llm ollama:qwen2.5:1.5b   # CPU smoke test
python -m evaluation.evaluate --system A0 --split dev --retrieval-only            # evidence recall, no LLM
python -m evaluation.stats --a data/runs/A0_... --b data/runs/A4_...              # bootstrap CI + McNemar
```

A0 dense RAG · A1 BM25+dense · A2 graph only · A3 no table metrics · A4 full agentic GraphRAG · A5 no routing · A6 hand-corrected KG · A7 A4 with the 3B generator. All systems share chunks, generator, token budget, citation prompt and the `Answer` contract. Each run writes a `RunRecord` to `data/runs/<run_id>/run.json`.

### GPU jobs

Everything that runs an LLM is a Colab/Kaggle notebook in [gpu/](gpu/README.md), fed by a private bundle (`python scripts/make_gpu_bundle.py`).

### Demo and local deployment

No public hosted URL is deployed; the Gradio web app ([app/app.py](app/app.py)) runs locally at `http://127.0.0.1:7860` (or with `--share` on Colab/Kaggle).

1. **Cached mode (no GPU or LLM server needed):**
   Populate `data/demo/cached_answers.jsonl` from an evaluation run (if not already present), then launch:
   ```bash
   python scripts/cache_demo_answers.py data/runs/<run_id>/answers.jsonl   # optional if cache already exists
   PYTHONPATH=src python app/app.py --cached --port 7860
   ```
2. **Live mode on CPU (Ollama):**
   Install Ollama, pull the 1.5B model, ensure `ollama serve` is running, and launch:
   ```bash
   ollama pull qwen2.5:1.5b
   HF_HUB_OFFLINE=1 PYTHONPATH=src python app/app.py --system A4 --llm ollama:qwen2.5:1.5b --port 7860
   ```
3. **Live mode on GPU (Colab / Kaggle T4, with public share link):**
   ```bash
   PYTHONPATH=src python app/app.py --system A4 --llm hf:Qwen/Qwen2.5-1.5B-Instruct --share
   ```

### QA benchmark

Authoring guide: [docs/qa_annotation_guide.md](docs/qa_annotation_guide.md). Tools: `scripts/qa_tools.py` (CSV import, quote check against the source text, Cohen's kappa, stratified locked dev/test split).

## Cleaning summary

Current metadata snapshot (42 documents):

- **Page triage:** 3,512 pages total; 1,175 classified as scanned and 70 empty after cleaning. Scans are found by body characters after header removal plus a rendered ink check.
- **OCR:** all 1,175 scanned pages have OCR output. Each OCR page is scored by the share of words found in the text-layer vocabulary; 599 are flagged as low quality and excluded, leaving 2,913 usable pages across the corpus.
- **Text normalisation:** Unicode NFKC, ligatures, quotes and dashes, whitespace, de-hyphenation across lines.
- **Header/footer removal:** repeated lines and page numbers removed during cleaning; per-document counts are in `data/processed/documents.csv`.
- **Metadata:** `doc_type` normalised and `year` derived where possible; some version dates and source URLs still need verification.
- **Duplicates:** exact and near-duplicate checks are recorded in `data/processed/documents.csv`; near-duplicate schedules are flagged, not removed, to preserve period comparisons.
- **Scaling:** per-document numeric features are log1p-transformed when skewed, then standardised and min-max scaled (`doc_features.csv`). Text is not scaled.

## Key findings

The detailed findings and figures in [reports/phase1_findings.md](reports/phase1_findings.md) have been refreshed for the 42-document corpus snapshot (with `02_eda.ipynb` and `03_preprocessing.ipynb` re-executed).

1. The current corpus spans BANK, FBR, SBP, and SECP; FBR remains the largest by usable tokens (about 67%).
2. SBP and SECP together contribute 16 documents. SECP text is retrieval-only; source URLs and version details need confirmation.
3. Page-level and parse outputs are not interchangeable: the current parse report covers 15,453 units, 5,388 parents, and 7,382 child chunks (maximum child length 447 tokenizer tokens).
4. The rule KG contains 13,907 nodes and 15,828 edges, with no edges lacking chunk provenance; LLM extractions have not yet been merged.
5. These are corpus/build checks, not benchmark results. The 20-item seed runs are smoke tests only; use the authored dev/test sets for claims about system performance.

## Running the notebooks

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/pip install -e .
winget install UB-Mannheim.TesseractOCR     # only needed to redo OCR
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning.ipynb notebooks/02_eda.ipynb notebooks/03_preprocessing.ipynb
```

The notebooks need the pipeline outputs above (`data/processed/pages.jsonl`). They save figures to `reports/figures/` and the scaled features to `data/processed/doc_features.csv`. Committed notebooks already include their outputs.

## Working on the project

Pick an issue, branch as `ws-a/12-short-name`, and open a PR that says `Closes #12`. CI must pass before merging.
