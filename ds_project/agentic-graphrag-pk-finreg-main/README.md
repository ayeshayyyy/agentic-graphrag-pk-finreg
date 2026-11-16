# Agentic GraphRAG for Pakistani Financial Regulations

Multi-hop QA and compliance analysis over SBP, SECP and FBR regulations, built for free T4 GPUs with 1-3B open models. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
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

26 public regulatory PDFs, 2,992 pages, about 1.27M usable tokens (Phase 1 snapshot, 2026-11-09):

| Regulator | Publisher | Documents | Pages | Content |
|---|---|---:|---:|---|
| BANK | HBL | 20 | 296 | Schedules of bank charges (SOBC), conventional and Islamic, 2024-2026 |
| BANK | Meezan Bank | 1 | 22 | Schedule of charges |
| FBR | Federal Board of Revenue | 5 | 2,674 | Income Tax Ordinance 2001, Income Tax Rules 2002, Finance Acts 2024-2026 |
| SBP, SECP | | 0 | 0 | Manual download pending (#7, #8) |

- **Sources and terms of use:** [docs/data_sources.md](docs/data_sources.md). FBR text may not be republished, and SECP declares `ai-train=no`, so only metadata, statistics, figures and short snippets are in git.
- **Per-document record:** `data/raw/manifest.csv` (URL, sha256, retrieval date) and `data/processed/documents.csv` (cleaned metadata and page/token counts).

## Data access

- **Raw PDFs:** Kaggle dataset [ayeshayyyyyy/ds-dataset-p](https://www.kaggle.com/datasets/ayeshayyyyyy/ds-dataset-p). Ask the repo owner for access if it is private. Download with the Kaggle CLI:
  ```
  kaggle datasets download -d ayeshayyyyyy/ds-dataset-p -p data/raw --unzip
  ```
- Put the files in `data/raw/bank/` and `data/raw/fbr/` (paths as in `manifest.csv`) and check them with `python -m ingest.scrape --verify`.
- Or re-collect the public sources with `python -m ingest.scrape --source all`. Files that changed upstream will fail the hash check.
- **Processed data in git:** `data/processed/triage.csv` (per page), `documents.csv`, `doc_features_raw.csv`, `doc_features.csv` (per document). Text outputs (`pages.jsonl`, `text/`, `ocr/`) are rebuilt locally.

## Pipeline

```
python -m ingest.scrape --verify     # 26/26 PDFs match the manifest
python -m ingest.triage              # data/processed/triage.csv: text / scanned / blank per page
python -m ingest.ocr --workers 6     # Tesseract on scanned pages, cached in data/processed/ocr/
python -m ingest.clean               # pages.jsonl + documents.csv
```

Then run the notebooks in order: `01_data_cleaning` → `02_eda` → `03_preprocessing`. Every step caches its output, so reruns are fast.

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

### Demo

```
python app/app.py --cached                       # no GPU: replays data/demo/cached_answers.jsonl
python app/app.py --llm ollama:qwen2.5:1.5b      # live on CPU
```

### QA benchmark

Authoring guide: [docs/qa_annotation_guide.md](docs/qa_annotation_guide.md). Tools: `scripts/qa_tools.py` (CSV import, quote check against the source text, Cohen's kappa, stratified locked dev/test split).

## Cleaning summary

- **Page triage:** 1,827 text pages, 1,165 scanned (Finance Acts 2025/2026 and Income Tax Rules), 0 blank. Scans are found by body characters after header removal plus a rendered ink check.
- **OCR:** all 1,165 scanned pages. Each OCR page is scored by the share of words found in the text-layer vocabulary; 602 pages under 0.6 (mostly Rules form screenshots) are flagged and excluded, leaving 2,390 usable pages.
- **Text normalisation:** Unicode NFKC, ligatures, quotes and dashes, whitespace, de-hyphenation across lines.
- **Header/footer removal:** 5,050 repeated lines and page numbers removed (3-4% of characters for most documents).
- **Metadata:** `doc_type` normalised, `year` derived for every document; `version_date` missing for the 3 Finance Acts, `status` unknown for all.
- **Duplicates:** 0 exact; 3 near-duplicate HBL schedules (5-gram Jaccard ≥ 0.8), flagged but kept for period comparisons.
- **Scaling:** per-document numeric features are log1p-transformed when skewed, then standardised and min-max scaled (`doc_features.csv`). Text is not scaled.

## Key findings

Full report with figures: [reports/phase1_findings.md](reports/phase1_findings.md).

1. 39% of pages are scanned; OCR is reliable on Gazette scans (median word validity 0.83-0.94) but not on the Rules' form screenshots (0.35).
2. The corpus is 81% BANK by documents but 78% FBR by tokens, and has no SBP/SECP documents yet. Sampling for QA must be stratified.
3. Pages are not chunks: bank pages have a median of 883 tokens (88% over 512) and FBR pages 472 (41% over 512).
4. Currency amounts per page (6.5 vs 0.24), not table shape, separate fee schedules from statutes, so MetricTuple extraction (#16) targets bank schedules.
5. Bank and FBR vocabularies barely overlap; HBL schedules from different periods are near-copies.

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
