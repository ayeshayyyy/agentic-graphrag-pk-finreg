# Handoff

**Last updated:** 2026-11-09. Update this file at the end of each work session.

**When the user says "continue", start at [Next task](#next-task) without asking what to do.** Check the "Waiting on the user" list first, but don't stop for it unless the task needs that item.

## Project state

- **Repo:** https://github.com/ayeshayyyy/agentic-graphrag-pk-finreg (private, branch `main`)
- **Plan:** `PROJECT_PLAN.md`. **Backlog:** GitHub issues, defined in `.github/issues.yml`. **Phase 1 plan:** `docs/phase1_plan.md`
- **Done:** plan, data contracts, scrapers (FBR, HBL, Meezan), manual import, CI, milestones, labels, 82 issues, **Phase 1 (page triage, OCR, cleaning, EDA, preprocessing, findings report)**
- **Data:** all 26 manifest PDFs (21 BANK, 5 FBR, 192 MB) are restored in `data/raw/` and pass `--verify`. `data/inbox/` holds an identical copy (git-ignored; import skips it by sha256). Raw PDFs are never committed.
- **Phase 1 work is on the local branch `phase1`, not yet pushed.** The user pushes it and opens the PR themselves (see "Waiting on the user").
- **Tests:** 45 passing locally, ruff clean
- **Current milestone:** M0 Data flowing → WS-A parsing

### Phase 1 checklist

| Item | Where | Status |
|---|---|---|
| Data cleaning | `src/ingest/{triage,ocr,clean}.py`, `notebooks/01_data_cleaning.ipynb` | Done |
| EDA + visualisations | `notebooks/02_eda.ipynb`, `reports/figures/` (15 PNGs) | Done |
| Written insights | `reports/phase1_findings.md` (11 insights, limitations, implications) | Done |
| Normalisation / scaling | `notebooks/03_preprocessing.ipynb`, `data/processed/doc_features.csv` | Done |
| README (profile, cleaning, findings, notebook instructions) | `README.md` | Done |
| Dataset links | `README.md` Data access | Placeholder `TODO(#12)` until the user shares the private link |
| Notebooks + processed dataset | `notebooks/`, `data/processed/*.csv` | Done |
| requirements.txt | `requirements.txt` | Done |

### Pipeline facts worth knowing

- Triage uses **body** characters (after removing repeated header lines) ≤ 40 plus a rendered ink ratio ≥ 0.003. Raw character counts miss Gazette scans because of their printed header.
- Tesseract 5 is installed at `C:\Program Files\Tesseract-OCR\tesseract.exe`. OCR is cached per page in `data/processed/ocr/`, so reruns skip finished pages. Use `--workers 6`.
- OCR pages with word validity < 0.6 are `low_quality` and excluded from usable text: 602 pages, 547 of them Income Tax Rules form screenshots.
- Notebooks were generated from spec scripts; edit the notebooks directly from now on and re-execute with `nbconvert --execute --inplace`.

## Next task

### Issue #15: Structure-aware PDF parsing

**Goal:** split each document into a hierarchy (part / chapter / section / clause for statutes; product / table / row for bank schedules) instead of pages.

**Inputs:** `data/processed/pages.jsonl` (`clean_text`, skip `low_quality` pages), `documents.csv` for `doc_type`.

**Steps**
1. Branch from `main` after the `phase1` PR is merged (or from `phase1` if it isn't yet).
2. Statutes: detect section headings (`^\d+[A-Z]*\.`), sub-sections `(1)`, clauses `(a)`, and Schedule/Part headings. Gazette OCR text keeps this numbering, so the same rules should work on OCR pages; check on Finance Act 2025.
3. Bank schedules: detect table header rows and product/section titles; keep header rows attached to their rows (needed by #16 and #17).
4. Output units that map onto the `Chunk` contract in `src/contracts/models.py`, with page spans.
5. Tests on small synthetic texts. Report coverage: share of usable tokens assigned to a section.

Phase 1 findings that shape this (see `reports/phase1_findings.md` section 6): pages are not chunks (bank median 883 tokens/page, FBR 472), and bank payload is currency amounts in tables.

### After that

1. **#16 Table extraction into MetricTuple**
2. **#17 Parent and child chunking** (children under ~450 tokens, parents 600-800); answer #55 with the embedder's own tokenizer
3. **#19 Build the seed slice**, which unblocks WS-B to WS-G. It works best with SBP documents, so check whether #7 is done

## Waiting on the user

| Item | Blocks | Status |
|---|---|---|
| Push the `phase1` branch and open the PR (`git push -u origin phase1`, then `gh pr create --base main --head phase1 ...`) | Phase 1 on GitHub; posting the drafted comments on #14/#55/#60 (`reports/phase1_findings.md` section 7) | Not done |
| CI workflow is at `ds_project/agentic-graphrag-pk-finreg-main/.github/workflows/ci.yml` in the remote repo, not at the repo root, so GitHub Actions probably doesn't run | "CI must pass before merging" | Not fixed; needs a decision on repo layout |
| Share raw PDFs in a private location (#12), then replace `TODO(#12)` in README | Teammates getting the data; dataset link for Phase 1 | Not done |
| Download SBP documents by hand (#7), per `docs/manual_download.md` | Corpus, most example questions | Not done, **highest priority** |
| Download SECP documents by hand (#8) | Cross-regulatory questions | Not done |
| Run `gh auth refresh -s project`, then `python scripts/sync_issues.py --repo ayeshayyyy/agentic-graphrag-pk-finreg --project "Agentic GraphRAG"` | Project board | Not done |
| GitHub usernames for Atika and Ibrahim | Inviting them to the private repo | Not provided |
| GitHub MCP server fails with an auth header error (`gh` CLI works) | Nothing critical | Not fixed |

When SBP/SECP PDFs arrive: `python -m ingest.scrape --manual-import` → `ingest.triage` → `ingest.ocr --workers 6` → `ingest.clean` → re-execute the three notebooks → update `reports/phase1_findings.md` and the README numbers.

## Rules to keep following

- **Never work around a site refusal.** SBP and SECP refuse automated access. No spoofed User-Agents, proxies, or browser automation to get past it. Blocked sources use manual import.
- **Don't train on SECP text.** Its `robots.txt` declares `ai-train=no`.
- **Never commit raw PDFs or extracted full text** (`pages.jsonl`, `data/processed/text/`, `data/processed/ocr/`). Review FBR's terms before publishing document text (`docs/data_sources.md`).
- **QA authors must never see the KG**, and the test split stays locked until M4.
- **Git (user's instruction, 2026-11-09):** the agent commits on local branches only. It never pushes, opens PRs, merges, or creates or comments on issues; it gives the user the commands instead. Commit messages still reference issues (`Refs #N` / `Closes #N`).
- **The git root is `C:/sem7/ds`, not this folder.** Stage only files inside `ds_project/agentic-graphrag-pk-finreg-main/`; never stage `assignment-1/` or `netflix_titles.csv`.
- **At the end of a session:** update this file and commit it. The user pushes.

## Environment notes

- **GitHub account must be `ayeshayyyy`.** This repo's local git config already sets that identity and uses `gh` for credentials. The machine's global git identity is `abeehazubair`, so don't remove the local config.
- **`gh` may not be on PATH.** In Bash: `export PATH="$PATH:/c/Program Files/GitHub CLI"`
- **Python:** use `.venv/Scripts/python` (3.13). Install with `pip install -r requirements.txt && pip install -e ".[dev]"`.
- **Run:** `.venv/Scripts/python -m pytest -q`, `.venv/Scripts/ruff check src tests scripts`, and `.venv/Scripts/python -m ingest.scrape --verify`
- **Console:** set `PYTHONIOENCODING=utf-8` before printing document text; the cp1252 console fails otherwise.
- **Shell:** create files with Write/Edit, not heredocs or sed, when they contain `\n` or `\u` escapes; Bash mangled them.
- **Scratch scripts:** don't name them after standard modules. `inspect.py` broke `bs4`.
