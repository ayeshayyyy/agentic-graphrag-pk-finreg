# Handoff

**Last updated:** 2026-11-05. Update this file at the end of each work session.

**When the user says "continue", start at [Next task](#next-task) without asking what to do.** Check the "Waiting on the user" list first, but don't stop for it unless the task needs that item.

## Project state

- **Repo:** https://github.com/ayeshayyyy/agentic-graphrag-pk-finreg (private, branch `main`)
- **Plan:** `PROJECT_PLAN.md`. **Backlog:** GitHub issues, defined in `.github/issues.yml`
- **Done:** plan, data contracts, scrapers (FBR, HBL, Meezan), manual import, CI, milestones, labels, 82 issues
- **Data:** `data/raw/manifest.csv` has 26 document records (21 BANK, 5 FBR), but the PDFs are **not present in this workspace checkout**. All 26 manifest paths are currently missing. The prior 2026-11-05 handoff recorded 26 local PDFs (192 MB); restore them from the private source before parsing. Raw PDFs are never committed.
- **Phase 1 readiness (checked 2026-11-09):** collection metadata, PDF signature/hash/duplicate checks, and source provenance are implemented. The current checkout has no raw PDFs, parsing/cleaning outputs, EDA notebooks, visualizations, or insights report. README coverage is incomplete for the academic checklist. Scaling is not applicable to the current document corpus.
- **Tests:** 28 passing, CI green
- **Current milestone:** M0 Data flowing, moving into WS-A parsing work

## Next task

### Before Issue #14: Restore the corpus

The current checkout has only the manifest, not the 26 referenced PDFs. Recover the files from the private data location or recollect the sources that allow automated access; keep blocked-source PDFs in `data/inbox/` until manual import. Then run `python -m ingest.scrape --verify`. Do not commit the PDFs.

### Issue #14: Page triage and OCR fallback

**Goal:** know which pages of each PDF have usable text, and get text from the pages that don't.

**Done when:** pages with no text layer go to Tesseract. Finance Act 2025 (`data/raw/fbr/federal-a17a0c7d2082.pdf`) is known to need this.

**Steps**
1. Branch: `git checkout -b ws-a/14-page-triage`
2. Add `pdfplumber` to `pyproject.toml` and install it in `.venv`.
3. Write `src/ingest/triage.py`: for each manifest document, record per page the page number, character count and a `text` or `scanned` class. Save to `data/processed/triage.csv`.
4. Run it on all 26 documents. Only the first 15 pages of the FBR files, the Meezan file and one HBL file have been sampled so far, so expect new findings. Report which documents need OCR and how many pages.
5. Choose the character threshold from the real results, not a guess.
6. Add OCR for `scanned` pages (`src/ingest/ocr.py`), caching output in `data/processed/` so reruns skip finished pages.
7. Add tests on small generated PDFs. CI must not need the real PDFs or Tesseract, so mock the OCR call.
8. Open a PR with `Closes #14`, confirm CI passes, and merge.

**OCR tooling:** Tesseract is **not installed**. Steps 1-5 don't need it. For step 6, try `winget install UB-Mannheim.TesseractOCR`. `pdftoppm` and `pdfinfo` are also missing, so render pages with `pypdfium2`, which comes with pdfplumber. If Finance Act 2025 alone needs OCR, running it on the free Colab or Kaggle CPU is a reasonable alternative.

### After that

1. **#15 Structure-aware PDF parsing**
2. **#16 Table extraction into MetricTuple**
3. **#17 Parent and child chunking** (children under ~450 tokens, parents 600-800)
4. **#19 Build the seed slice**, which unblocks WS-B to WS-G. It works best with SBP documents, so check whether #7 is done

## Waiting on the user

| Item | Blocks | Status |
|---|---|---|
| Run `gh auth refresh -s project`, then run `python scripts/sync_issues.py --repo ayeshayyyy/agentic-graphrag-pk-finreg --project "Agentic GraphRAG"` | Project board. Its board step is untested and may need default columns | Not done |
| Download SBP documents by hand (#7), per `docs/manual_download.md` | Corpus, most example questions | Not done, **highest priority** |
| Download SECP documents by hand (#8) | Cross-regulatory questions | Not done |
| Share raw PDFs in a private location (#12) | Teammates getting the data | Not done |
| GitHub usernames for Atika and Ibrahim | Inviting them to the private repo | Not provided |

## Rules to keep following

- **Never work around a site refusal.** SBP and SECP refuse automated access. No spoofed User-Agents, proxies, or browser automation to get past it. Blocked sources use manual import.
- **Don't train on SECP text.** Its `robots.txt` declares `ai-train=no`.
- **Never commit raw PDFs.** Review FBR's terms before publishing document text (`docs/data_sources.md`).
- **QA authors must never see the KG**, and the test split stays locked until M4.
- **GitHub work:** one branch per issue (`ws-a/14-short-name`), PRs say `Closes #N`, and CI must pass before merging. Update `.github/issues.yml` when the backlog changes.
- **At the end of a session:** update this file, commit it and push.

## Environment notes

- **GitHub account must be `ayeshayyyy`.** This repo's local git config already sets that identity and uses `gh` for credentials. The machine's global git identity is `abeehazubair`, so don't remove the local config.
- **`gh` may not be on PATH.** In Bash: `export PATH="$PATH:/c/Program Files/GitHub CLI"`
- **Python:** use `.venv/Scripts/python`. The package is installed in editable mode.
- **Run:** `.venv/Scripts/python -m pytest -q`, `.venv/Scripts/ruff check src tests scripts`, and `.venv/Scripts/python -m ingest.scrape --verify`
- **Shell:** very long multi-file heredocs failed in Bash, so create files with the Write tool.
- **Scratch scripts:** don't name them after standard modules. `inspect.py` broke `bs4`.
- **Console:** a `�` in titles is a display issue only. The saved data is correct.
