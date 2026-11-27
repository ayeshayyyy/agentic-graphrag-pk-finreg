# Phase 1 findings: data cleaning, EDA and preprocessing

**Date:** 2026-11-27 (refreshed for 42-doc corpus; initial 26-doc snapshot 2026-11-09) · **Branch:** `done` · **Issues:** #14 (page triage + OCR), #60 (scanned PDFs), #55 (chunk size vs. 512 tokens)

Notebooks: [01 data cleaning](../notebooks/01_data_cleaning.ipynb) · [02 EDA](../notebooks/02_eda.ipynb) · [03 preprocessing](../notebooks/03_preprocessing.ipynb). Figures are in [`reports/figures/`](figures/).

## 1. Dataset profile

| | Documents | Pages | Usable pages | Usable tokens (cl100k) |
|---|---:|---:|---:|---:|
| BANK: HBL schedules of charges | 20 | 296 | 296 | 258,963 |
| BANK: Meezan Bank schedule of charges | 1 | 22 | 22 | 13,981 |
| FBR: Ordinance, Rules, Finance Acts 2024-2026 | 5 | 2,674 | 2,077 | 997,944 |
| SBP: Prudential Regulations & circulars | 14 | 223 | 222 | 102,334 |
| SECP: Companies & Dividend Regulations | 2 | 297 | 296 | 115,165 |
| **Total** | **42** | **3,512** | **2,913** | **1,488,387** |

- **Unit of observation:** a PDF page (3,512 across 42 documents in `data/processed/documents.csv`).
- **Document types:** 21 `schedule-of-charges`, 3 `amending-act` (Finance Acts), 1 `ordinance`, 3 `rules`, 6 `regulation`, 8 `circular`.
- **Sources and licences:** [`docs/data_sources.md`](../docs/data_sources.md). Raw PDFs and extracted text are not in git. The record of every file is `data/raw/manifest.csv` (sha256, URL, retrieval date).

FBR documents in detail:

| doc_id | Title | Pages | Scanned | Low-quality OCR | Usable tokens |
|---|---|---:|---:|---:|---:|
| federal-1b611d31c667 | Income Tax Ordinance 2001 (to 30.06.2026) | 839 | 0 | 0 | 481,145 |
| federal-6748584fa32d | Income Tax Rules 2002 (to 15.09.2026) | 1,198 | 696 | 547 | 284,402 |
| federal-a17a0c7d2082 | Finance Act 2025 | 292 | 290 | 33 | 96,551 |
| federal-49ad283594c4 | Finance Act 2026 | 256 | 179 | 22 | 95,294 |
| federal-6b12faf0b1e9 | Finance Act 2024 | 89 | 0 | 0 | 38,210 |

## 2. Cleaning steps and their effect

Pipeline: `ingest.triage` → `ingest.ocr` → `ingest.clean`. Every step is a small pure function in `src/ingest/` with unit tests (`tests/test_preprocessing.py`, 45 tests).

| # | Step | Result |
|---|---|---|
| 1 | **Page triage**: count body characters after removing repeated headers; classify pages with ≤ 40 body chars as scanned if they carry ink (rendered ink ratio ≥ 0.003), otherwise blank | 1,827 text pages, 1,165 scanned, 0 blank |
| 2 | **OCR** of scanned pages (Tesseract 5, 300 dpi, cached per page) | 1,165 pages OCR'd |
| 3 | **OCR quality check**: share of OCR words found in the vocabulary of the text-layer pages; < 0.6 is flagged low quality and excluded from usable text | 602 pages flagged (547 of them are Rules e-filing form screenshots) |
| 4 | **Unicode normalisation**: NFKC, ligatures, quotes, dashes, non-breaking spaces | applied to all pages |
| 5 | **De-hyphenation** across line breaks, whitespace collapse | applied to all pages |
| 6 | **Header/footer removal**: lines in the top or bottom 3 of a page whose word-set key repeats on ≥ 20% of a document's pages, plus standalone page numbers | 5,050 lines removed; most documents lose 3-4% of characters, Meezan 11.8% (underscore rules) |
| 7 | **Empty pages** after cleaning | 69, all Rules OCR pages, all already flagged low quality |
| 8 | **Metadata cleaning**: `doc_type` to kebab-case, `year` derived from the date, title or text; missing fields reported | `version_date` empty for the 3 Finance Acts (12%); `status` unknown for all 26 |
| 9 | **Duplicates**: exact by sha256/URL/id; near-duplicates by word 5-gram Jaccard ≥ 0.8 (flagged, not deleted) | 0 exact; 3 near-duplicates (HBL SOBC Jan-Jun 2025, Jul-Dec 2025, Jan-Jun 2026; Jaccard 0.86-0.88) |

Characters: 4.89M raw → 4.12M clean on usable pages.

**Outputs:** `data/processed/triage.csv` (per page, committed), `documents.csv` (per document, committed), `doc_features_raw.csv` and `doc_features.csv` (per document, committed). `pages.jsonl`, `text/` and `ocr/` hold document text and stay git-ignored.

## 3. Key insights

1. **Scanned pages are a large part of the FBR corpus, not an edge case.** 1,165 of 2,992 pages (39%) have no text layer: almost all of Finance Act 2025 (290/292), most of Finance Act 2026 (179/256) and 696 pages of the Income Tax Rules. Page triage must count *body* characters: the printed Gazette header gives scanned pages 48-58 characters of real text, so a raw character threshold finds zero scanned pages. *Figures: `01_triage_header_effect.png`, `01_triage_body_chars.png`, `01_triage_ink.png`, `02_page_classes.png`.*

2. **OCR works on Gazette scans but not on form screenshots.** Median word validity is 0.94 for Finance Act 2025 and 0.83 for Finance Act 2026, but 0.35 for the Rules pages, which are screenshots of e-filing forms. 547 of those 696 Rules pages fall below the 0.6 cut-off and are excluded. *Figure: `01_ocr_quality.png`.*

3. **Class imbalance cuts both ways.** By document count the corpus is 81% BANK (21/26); by usable tokens it is 78% FBR. SBP and SECP have no documents yet. 19 of the 21 bank documents come from HBL. *Figure: `02_composition.png`.*

4. **Document sizes span three orders of magnitude.** Bank addenda have 1-4 pages, full schedules 26-37, and the Ordinance and Rules 839 and 1,198 pages. Counts need log scales and size features need a log transform before scaling. *Figure: `02_pages_per_document.png`.*

5. **A page is not a chunk.** Bank pages are the denser ones: median 883 tokens per page with 88% over the 512-token embedder limit. FBR pages have a median of 472 tokens, and 41% are over 512. Both families must be split below page level. *Figure: `02_tokens_per_page.png`.*

6. **Currency amounts, not table shape, separate fee schedules from statutes.** Median table-like line share is 0.13 (BANK) vs 0.10 (FBR), but currency amounts per page are 6.5 vs 0.24. *Figure: `02_numeric_density.png`.*

7. **The two families barely share vocabulary.** BANK top terms are fee-table cells ("rs", "charges", "flat", "free", "nil") and products; FBR top terms are legal structure ("shall", "section", "sub-section", "clause"). Cross-family TF-IDF cosine stays below about 0.25. *Figures: `02_top_terms.png`, `02_similarity_heatmap.png`.*

8. **HBL schedules are near-copies of each other.** 16 document pairs have TF-IDF cosine ≥ 0.9, all within HBL, and 3 conventional schedules pass 5-gram Jaccard 0.8. The differences between periods are exactly the facts that "how did this fee change?" questions need, so they are flagged, not removed. *Figure: `02_similarity_heatmap.png`.*

9. **Size features are collinear; dense pages are money pages.** Spearman ρ(pages, tokens) = 0.99, ρ(tokens_per_page, currency per page) = 0.78, ρ(table share, heading share) = 0.55. Table share is unrelated to document length (ρ ≈ 0). With n = 26, |ρ| < 0.4 is treated as noise. *Figure: `02_feature_correlation.png`.*

10. **The corpus is current.** All documents are from 2024-2026; 25 of 26 are from 2025-2026. Version history exists only for HBL schedules and the three Finance Acts. *Figure: `02_years.png`.*

11. **After log transform and scaling, the documents fall into three groups:** FBR statutes (PC2, length vs. heading density), full bank schedules and short bank addenda (PC1). PC1 and PC2 explain 40% and 24% of variance. Without scaling, `tokens` (range 200-480,000) would dominate. *Figures: `03_scaling_before_after.png`, `03_pca_scaled_features.png`.*

## 4. Normalisation and scaling

- **Text** is normalised (section 2) but keeps its case, numbers and word forms. Lowercasing and stop-word removal happen only inside the TF-IDF analyses. No stemming: it would damage legal terms and section labels.
- **Numeric per-document features** (`pages`, `tokens`, `tokens_per_page`, `numeric_token_share`, `table_line_share`, `heading_line_share`, `mean_line_words`, `currency_mentions_per_page`): features with skew > 1 get `log1p`, then `StandardScaler` (z-score) and `MinMaxScaler` ([0, 1]). Raw, `_z` and `_minmax` columns are saved in `data/processed/doc_features.csv`.
- Scaling applies only to these derived features. Text embeddings are not scaled this way.

## 5. Limitations

- **No SBP or SECP documents.** Both block automated access, so they need manual download (#7, #8). Every regulator-level statistic above describes BANK + FBR only.
- **Bank coverage is HBL-heavy** (20 of 21). "Bank" findings are really HBL findings until more banks are added (#11).
- **Income Tax Rules forms are mostly unusable** after OCR (547 pages excluded). Recovering them needs a layout-aware form parser or the source e-filing templates, not more OCR tuning.
- **OCR quality score is a proxy.** It measures vocabulary overlap, not character accuracy; it can't catch wrong numbers inside otherwise valid text. Numbers taken from OCR pages need checking against a text-layer source where one exists.
- **Metadata gaps:** `status` (in force / superseded) is unknown for every document, and Finance Acts have no `version_date`.
- **n = 26 documents** for the correlation and PCA analyses. They describe this corpus mix, not general relationships.
- **Token counts use cl100k** as a stand-in; the planned embedder's tokenizer (#55) will give somewhat different numbers.

## 6. Implications for later issues

- **#13 Curation:** keep all HBL period versions (flagged as near-duplicates) for change questions; decide `status` per document; add SBP/SECP before freezing the corpus.
- **#15 Structure-aware parsing:** statutes need section and clause boundaries; Gazette OCR text keeps its section numbering, so the same parser can run on OCR pages. Exclude `low_quality` pages.
- **#16 MetricTuple extraction:** the payload is in bank schedules (about 6.5 currency amounts per page). Keep table header rows with values.
- **#17 Chunking / #55:** chunk below page level everywhere. Statutes split on sections and clauses (parents 600-800, children < 450 tokens). Bank schedules split on table rows or product sections, repeating the header row in each child.
- **#37/#38 QA authoring and #22 gold sets:** stratify sampling by regulator and document. Uniform-by-chunk sampling would be almost all FBR; uniform-by-document almost all HBL.

## 7. Issue comment drafts (for the user to post)

The agent does not post to GitHub. Paste these on the issues once the `phase1` branch is pushed.

**#14 Page triage and OCR fallback**

> Done on branch `phase1` (`src/ingest/triage.py`, `src/ingest/ocr.py`, `src/ingest/clean.py`).
> - Triage counts body characters after header removal (the Gazette header gives scanned pages 48-58 chars, so raw counts miss them) and confirms scans with a rendered ink ratio. 1,827 text pages, 1,165 scanned, 0 blank.
> - Scanned: Finance Act 2025 (290/292), Finance Act 2026 (179/256), Income Tax Rules (696/1,198). All 1,165 OCR'd with Tesseract 5 at 300 dpi, cached under `data/processed/ocr/`.
> - Tests use fpdf2-generated PDFs and a mocked OCR call, so CI needs neither the corpus nor Tesseract.
> - Details: `reports/phase1_findings.md`, `notebooks/01_data_cleaning.ipynb`.

**#60 Scanned-PDF decision**

> Decision: OCR every scanned page, then score OCR quality as the share of words found in the text-layer vocabulary, and exclude pages under 0.6.
> - Gazette scans OCR well: median 0.94 (Finance Act 2025), 0.83 (Finance Act 2026). 55 pages excluded across both.
> - Income Tax Rules pages are e-filing form screenshots: median 0.35, 547 of 696 excluded. These need a form-aware approach if they turn out to matter for QA; they are flagged `low_quality` in `pages.jsonl`.
> - Numbers from OCR pages should be checked against a text-layer source where one exists.

**#55 Chunk size vs. 512-token limit**

> Measured with cl100k: bank pages median 883 tokens (88% over 512), FBR pages median 472 (41% over 512). Pages can't be chunks for either family; see `reports/figures/02_tokens_per_page.png`. Recount with the embedder's own tokenizer once it is chosen.
