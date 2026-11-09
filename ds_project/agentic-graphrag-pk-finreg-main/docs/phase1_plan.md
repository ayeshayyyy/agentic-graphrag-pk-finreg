> **Status (2026-11-09):** executed on local branch `phase1`. Deviations: everything is on one branch (no per-step PRs or new issues, per the user); the issue comments are drafted in `reports/phase1_findings.md` section 7 instead of posted. Results: `reports/phase1_findings.md`.

# Phase 1 completion plan (data cleaning, EDA, preprocessing, docs)

## Context

The academic Phase 1 checklist needs: data cleaning, EDA with visualizations, written insights, normalization/scaling, a README with dataset profile, cleaning summary and findings, dataset access links, notebooks plus a processed dataset, and `requirements.txt`. The 2026-11-09 audit found most of these missing.

**Facts checked in this session (they change the audit's conclusions):**
- **The corpus is back.** All 26 manifest PDFs (192 MB) are in `data/raw/bank` and `data/raw/fbr`. An identical copy is in `data/inbox/` (git-ignored). The "restore the corpus" blocker in `HANDOFF.md` is out of date.
- `.venv` does not exist. System Python is 3.13.7 (`python`), so the venv must be recreated.
- `data/processed/**` is git-ignored except `.gitkeep`.
- Related GitHub issues: **#14** page triage + OCR (WS-A, high), **#60** scanned-PDF decision, **#55** chunks vs. 512-token limit, **#12** private shared data location, **#7/#8** SBP/SECP manual downloads (user only), **#13** curation (needs #7/#8). There is no issue for EDA or the report yet.
- Reusable code: `ingest.collector.Manifest` (loads `manifest.csv`), `ingest.collector.verify_pdf`, `ingest.scrape.verify_all`, and the `SourceDoc` / `Chunk` contracts in `src/contracts/models.py`.

Goal: an agent in auto mode can run this end to end on the 26 documents now. The same pipeline reruns without changes when the user later adds SBP/SECP PDFs.

## Git workflow (user's instruction, overrides HANDOFF's PR rules for this work)
- Do all the work on **one local branch, `phase1`**: `git checkout -b phase1` from `main`. Make one commit per step below.
- **The agent never pushes**: no PRs, no merges, no `gh issue create`, no issue comments.
- Where a step below says "PR", "open an issue" or "comment on #N", make a local commit instead. Put `Refs #14` / `Refs #60` in the commit message, and write the issue comment text into `reports/phase1_findings.md`.
- At the end, give the user the exact commands to push `phase1` themselves and open the PR.

## Rules auto mode must follow (from HANDOFF.md)
- Never commit PDFs or extracted full text. Commit only code, notebooks, figures, metadata-level CSVs and reports.
- Never scrape SBP/SECP or work around a site refusal.
- Use the repo's local git identity (`ayeshayyyy`). Don't change the global config.
- Create files with the Write tool, not long heredocs. Don't name scratch scripts after stdlib modules.

## Step 0: Environment and data check (no branch)
1. `python -m venv .venv` then `.venv/Scripts/pip install -e ".[dev]"`.
2. `.venv/Scripts/python -m pytest -q` should report 28 passing.
3. `.venv/Scripts/python -m ingest.scrape --verify` should verify all 26. If any fail, stop and report.
4. Leave `data/inbox/` alone. It is a duplicate and import skips duplicates by sha256.

## Step 1: Issue #14 page triage + OCR (branch `ws-a/14-page-triage`)
Follow the steps already in `HANDOFF.md`:
- Add `pdfplumber` to `pyproject.toml` dependencies.
- `src/ingest/triage.py`: for each manifest doc and each page, write `doc_id, page, n_chars, n_words, has_images, class (text|scanned)` to `data/processed/triage.csv`. CLI: `python -m ingest.triage`.
- Pick the char threshold from the real distribution and record the reasoning in the module docstring.
- `src/ingest/ocr.py`: render with `pypdfium2`, OCR with `pytesseract`, and cache per page under `data/processed/ocr/<doc_id>/<page>.txt`.
  - Try `winget install UB-Mannheim.TesseractOCR` first.
  - **If Tesseract can't be installed, don't block.** Mark those pages `needs_ocr`, report them, and move on. Finance Act 2025 (`federal-a17a0c7d2082`) is the known case.
- Tests use small generated PDFs. Add `fpdf2` to the dev extras and mock OCR. CI must not need real PDFs or Tesseract.
- PR with `Closes #14`, and comment on #60 with the findings.

## Step 2: Text extraction and cleaning (branch `ws-a/phase1-eda`)
First open an issue: "Phase 1: cleaning, EDA and data report" (WS-A, milestone M0). Add it to `.github/issues.yml` too.

`src/ingest/clean.py` (CLI `python -m ingest.clean`) reads PDFs + `triage.csv` + OCR cache and writes:
- `data/processed/pages.jsonl` (ignored): `doc_id, page, source (text|ocr), raw_text, clean_text`.
- `data/processed/documents.csv` (committed with `-f` or via a gitignore exception): manifest columns plus `page_count, scanned_pages, total_chars, total_tokens, year, duplicate_of, near_dup_max_sim`.

Cleaning steps, each a small pure function with a unit test:
1. Unicode NFKC, fix ligatures, unify quotes and dashes, collapse whitespace.
2. Join words hyphenated across line breaks.
3. Remove repeated headers and footers: lines whose normalized form appears on at least 50% of a document's pages. Also strip standalone page numbers.
4. Drop empty pages and log them.
5. Metadata cleaning: report empty or inconsistent manifest fields. Derive `year` from `version_date`, the title or the text. Normalize `doc_type` labels.
6. Duplicates: exact (sha256, already checked) and near-duplicate (MinHash or TF-IDF cosine on clean text). The 21 HBL schedules of charges are probably near-duplicates across periods. Flag them, don't delete them, and give a keep/drop recommendation for #13.

Add a gitignore exception so the metadata-level outputs are committed:
`!data/processed/documents.csv`, `!data/processed/triage.csv`, `!data/processed/doc_features.csv`.

## Step 3: Notebooks (same branch)
Add an `eda` extra to `pyproject.toml`: `pandas, matplotlib, seaborn, scikit-learn, jupyter, nbconvert, ipykernel, tiktoken` (or a HF tokenizer matching the planned embedder for #55). Notebooks import from `src/`. They contain no long logic.

- `notebooks/01_data_cleaning.ipynb`: before/after examples per cleaning step, header/footer removal counts, empty and scanned pages, missing-metadata table, duplicate and near-duplicate table.
- `notebooks/02_eda.ipynb`: save every figure to `reports/figures/NN_name.png`, with a markdown cell under each saying what it shows.
  - Docs by regulator and doc_type. **Class imbalance:** 21 BANK, 5 FBR, 0 SBP/SECP.
  - Pages per doc, chars per page histogram, text vs scanned share per doc.
  - Token length distribution per page, plus how many sections would exceed 450/512 tokens (feeds #17 and #55).
  - Document similarity heatmap: TF-IDF cosine across docs. This is the meaningful stand-in for a correlation heatmap.
  - Correlation heatmap of the numeric doc features (pages, chars, tokens, numeric-token density, table-like line ratio).
  - Top terms per regulator by TF-IDF.
  - Numeric/fee density, which shows where MetricTuple tables live (#16).
  - Year distribution.
- `notebooks/03_preprocessing.ipynb`: text normalization summary, then a numeric doc-feature table. Apply `StandardScaler` and `MinMaxScaler` and show the before/after distributions. State plainly that scaling only applies to these derived features, not to the text. Save `data/processed/doc_features.csv` (raw + scaled columns).
- Run all notebooks headless with `.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb` and commit them with outputs. Check that outputs show no full document text beyond short snippets (FBR terms note).

## Step 4: Written insights, README, requirements
- `reports/phase1_findings.md`: dataset profile, cleaning steps with counts, 8-12 numbered insights each tied to a figure, limitations (no SBP/SECP yet, OCR status, near-duplicates), and implications for #13/#15/#16/#17.
- `README.md`: add these sections:
  - **Dataset** (sources, 26 docs, regulators, sizes, licence notes linking `docs/data_sources.md`)
  - **Data access** (private Drive/Kaggle link placeholder `TODO(#12)`, plus "place PDFs in `data/raw/`, run `--verify`")
  - **Pipeline** (`ingest.triage` → `ingest.ocr` → `ingest.clean` → notebooks)
  - **Cleaning summary**
  - **Key findings** (link to the report)
  - **Running the notebooks**
- `requirements.txt`: pinned direct runtime + eda deps (take versions from `.venv/Scripts/pip freeze`, filtered to the direct deps), with the header comment "mirrors pyproject.toml; install with `pip install -r requirements.txt && pip install -e .`".
- CI: keep installing `.[dev]` only. Make sure the tests don't import notebook-only packages.
- `ruff check src tests scripts` and `pytest -q` must pass. Open a PR with `Closes #<new issue>` and merge once CI is green.

## Step 5: Wrap up
- Update `HANDOFF.md`:
  - Mark the corpus as restored and record Phase 1 status per checklist item.
  - Set Next task to #15.
  - Update the "Waiting on the user" list.
- Save a copy of this plan as `docs/phase1_plan.md`.
- Commit on `phase1`. **Don't push.**
- Give the user these commands:
  ```
  git push -u origin phase1
  gh pr create --base main --head phase1 --title "Phase 1: cleaning, EDA, preprocessing" --body "Closes #14"
  ```
  Then they check that CI is green on the PR.

## Only the user can do these (they don't block auto mode)
- **#12:** upload `data/raw/` to a private Google Drive or Kaggle dataset and give the link. The agent then replaces the README `TODO(#12)` and closes #12.
- **#7 / #8:** download SBP and SECP PDFs by hand into `data/inbox/` with `inbox.csv`. The agent then runs `python -m ingest.scrape --manual-import` → triage → clean → re-executes the notebooks → updates the findings.
- Install Tesseract if winget needs admin rights.
- Fix the GitHub MCP connection if wanted. It failed with an auth header error this session, but the `gh` CLI works.

## Verification
- `pytest -q` and `ruff` are green locally and in CI on both PRs.
- `python -m ingest.scrape --verify` shows 26/26 OK.
- `python -m ingest.triage && python -m ingest.clean` regenerate the outputs from a clean `data/processed/`. Run them twice: the second run uses the OCR cache.
- `nbconvert --execute` on all 3 notebooks finishes without errors, and `reports/figures/` has every referenced PNG.
- `git status` after the commits shows no PDFs and no `pages.jsonl` tracked (`git ls-files data | grep -v manifest`).
- Phase 1 checklist mapping: each item points to a file (cleaning → 01 nb + `clean.py`; EDA/viz → 02 nb + figures; insights → `phase1_findings.md`; scaling → 03 nb + `doc_features.csv`; README; links → README Data access; processed data → `data/processed/*.csv`; deps → `requirements.txt`).
