# Handoff

**Last updated:** 2026-11-09. Update this file at the end of each work session.

**When the user says "continue", start at [Next task](#next-task) without asking what to do.** Check the "Waiting on the user" list first, but don't stop for it unless the task needs that item.

## Project state

- **Repo:** https://github.com/ayeshayyyy/agentic-graphrag-pk-finreg (private, branch `main`)
- **Plan:** `PROJECT_PLAN.md`. **Backlog:** GitHub issues, defined in `.github/issues.yml`. **Phase 1 plan:** `docs/phase1_plan.md`
- **Done:** plan, data contracts, scrapers (FBR, HBL, Meezan), manual import, CI, milestones, labels, 82 issues, **Phase 1 (page triage, OCR, cleaning, EDA, preprocessing, findings report)**
- **Data:** all 26 manifest PDFs (21 BANK, 5 FBR, 192 MB) are restored in `data/raw/` and pass `--verify`. `data/inbox/` holds an identical copy (git-ignored; import skips it by sha256). Raw PDFs are never committed.
- **Phase 1 was merged into `main`** (PRs #83, #84, #85, 2026-11-09). The raw PDFs are on Kaggle: `ayeshayyyyyy/ds-dataset-p` (#12, closed).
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
| Dataset links | `README.md` Data access (Kaggle: ayeshayyyyyy/ds-dataset-p) | Done |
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
1. Branch from `main`.
2. Statutes: detect section headings (`^\d+[A-Z]*\.`), sub-sections `(1)`, clauses `(a)`, and Schedule/Part headings. Gazette OCR text keeps this numbering, so the same rules should work on OCR pages; check on Finance Act 2025.
3. Bank schedules: detect table header rows and product/section titles; keep header rows attached to their rows (needed by #16 and #17).
4. Output units that map onto the `Chunk` contract in `src/contracts/models.py`, with page spans.
5. Tests on small synthetic texts. Report coverage: share of usable tokens assigned to a section.

Phase 1 findings that shape this (see `reports/phase1_findings.md` section 6): pages are not chunks (bank median 883 tokens/page, FBR 472), and bank payload is currency amounts in tables.

### After that

Follow [Roadmap to completion](#roadmap-to-completion) from Stage 3 onward. #15 is the first item of Stage 3; Stage 2 is mostly waiting on the user's SBP/SECP downloads.

## Roadmap to completion

Everything left after Phase 1, in order, until the project is finished. Sources: `PROJECT_PLAN.md` (workstreams, milestones) and the GitHub issues.

**Who does what:**
- **Agent** means code work Claude can do in a session.
- **You** means human-only work: manual downloads, annotation, GPU sessions, raters, decisions.

**How proposal fixes close:** the proposal-fix issues (#55-#73) are listed under the stage that resolves them. Close each one when that stage's work implements it.

**Critical path:** WS-A corpus/parsing → WS-B KG → WS-C agents → experiments → paper.

**Slowest human task:** WS-E QA authoring. Start #36/#37 early and run it in parallel with everything else.

**Lanes for 3 people:**
- Data: WS-A, then WS-E.
- Graph: WS-B, then WS-C.
- Evaluation: WS-D, WS-F, WS-G.
- Everyone shares WS-H (paper).

### Stage 2: Finish the corpus (WS-A → M2)

- **You:**
  - #7 SBP and #8 SECP manual downloads into `data/inbox/` with `inbox.csv` (`docs/manual_download.md`). **Highest priority.**
  - Optional: #9 ask SBP/SECP about research access.
- **Agent:**
  - Run the new documents through the pipeline: `ingest.scrape --manual-import` → `ingest.triage` → `ingest.ocr` → `ingest.clean`.
  - Re-execute the three notebooks; refresh `reports/phase1_findings.md` and the README numbers.
  - #10 resolve the Meezan dead schedule links.
  - #11 add 2-3 more bank adapters, with product terms (loan rescheduling, account opening), not only fees.
- **Both:** #13 curate the final 15-20 documents around the proposal's three example questions, including the amending circulars. Needs #7/#8.
- **Done when:** the curated list with reasons is in `docs/corpus.md`, `--verify` passes, and the Kaggle dataset is updated.

### Stage 3: Parsing and chunking (WS-A → M2), agent

- **#15 Structure-aware parsing** (details in Next task).
  - Statutes split into part / section / sub-section / clause.
  - Bank schedules split into product / table / row.
  - Skip `low_quality` pages.
- **#16 Table extraction into `MetricTuple`.** Use per-family rules, handle merged cells and tables that span pages, and keep the header row with every value.
- **#17 Parent/child chunking.** Children under 450 tokens are embedded; parents of 600-800 tokens go to the LLM. Re-count with the bge-small tokenizer and close **#55**.
- Close **#60** (OCR decision, done in Phase 1).
- **Done when:**
  - section labels are correct on a 10-page sample per document family;
  - metric values match the PDF exactly on hand-checked tables;
  - all chunks validate against `Chunk`.
  - Report the measured accuracy (it goes in the paper).

### Stage 4: Foundations (WS-0, finishes M0)

- **Agent:** #19 seed slice in `data/seed/`:
  - 2-3 real excerpts (SBP if available), 30-50 hand-made nodes, about 20 QA items and sample `Answer` JSON;
  - all validate against `src/contracts/models.py`;
  - it doubles as the CI fixture; keep these items out of the final test split.
- **You and agent:** #20 T4 spike on Colab or Kaggle, recorded in `docs/infra.md`:
  - 4-bit loading of Qwen2.5-1.5B and a 3B model with fp16 compute;
  - constrained JSON (Outlines or vLLM) and its throughput;
  - Colab/Kaggle quotas;
  - model licences (Llama 3.2 is gated; Qwen2.5-3B has a different licence).
- **You:**
  - Move or copy the CI workflow to the repo root so GitHub runs it.
  - Run `sync_issues.py` for the project board.
  - Invite the teammates.
- **Unblocks:** WS-B to WS-G.

### Stage 5: Walking skeleton (M1)

One seed question runs end to end through every part.

- **KG (WS-B):**
  - #21 ontology in `docs/ontology.md`. Resolves **#56** (Regulator/Regulation/Provision nodes), **#57** (RequiredDocument), **#58** (provenance on every edge), **#59** (AMENDS/SUPERSEDES, effective_date, status).
  - #22 gold extraction set: about 30 chunks across regulators, annotated by **you or teammates**.
- **Agents (WS-C), agent, LangGraph:**
  - #28 query parser and entity linker; constrained decoding resolves **#61**.
  - #29 graph traversal: 2-3 hops, hub penalty, skips superseded edges.
  - #30 coverage check and FAISS vector fallback.
  - #31 context fusion and synthesis: fixed token budget, abstain option.
  - #32 citation validator, written as code: every citation and number must appear in the context.
  - #33 LangGraph flow with guards: one retry at most, timeouts, full trace.
- **Baseline (WS-D), agent:** #34 dense FAISS RAG (A0), with the same chunks, generator, budget, citation prompt and `Answer` contract.
- **Evaluation (WS-F), agent:**
  - #41 `evaluate --system X --split dev|test` writing a `RunRecord`.
  - #42 automatic metrics. Resolves **#64** (evidence recall for all systems) and **#65** (key-fact scoring instead of exact match).
- **Demo (WS-G), agent:** #47 Gradio UI on canned answers (with disclaimer and snapshot date); #48 PyVis evidence subgraph.
- **QA (WS-E), you or teammates, never looking at the KG:**
  - #36 annotation guide.
  - #37 pilot 30 questions and measure agreement. This resolves **#62** (benchmark circularity).
- **Done when:** a seed question gets a cited `Answer` from both the graph system and the baseline, `evaluate` scores it, and the UI shows it.

### Stage 6: Full corpus (M2)

- **KG, agent unless marked:**
  - #23 rule-based pass: tables become metric edges; structure becomes Provision/Regulation nodes.
  - #24 LLM extraction with constrained decoding.
  - #25 bake-off on the #22 gold set: 1.5B vs. 3B, zero-shot vs. few-shot. Use the winner.
  - #26 canonicalisation: alias dictionary plus embedding merges; **you** review the core 100 entities by hand.
  - #27 build and save the NetworkX graph (JSON); report triple precision and recall.
- **Baseline, agent:** #35 BM25 + dense hybrid (A1).
- **Paper (WS-H), you with agent help:**
  - #50 related work with verified references (add GraphRAG, LightRAG, HippoRAG).
  - #51 novelty search log.
  - Resolves **#69** (citation debris), **#70** (verify named systems), **#71** (support or soften "first" claims).
- **Done when:** every edge has provenance and A0/A1 run on the full corpus.

### Stage 7: Dev results (M3)

- **QA, you and teammates:**
  - #38 scale to 300-500 questions from the source documents, about 10% unanswerable (resolves **#68**).
  - #39 a second independent reviewer on every item; report Cohen's kappa.
  - #40 add gold paths as a separate pass, then a 30/70 dev/test split stratified by type and hops (resolves **#67**). **Lock the test split.**
- **Evaluation, agent:** #43 faithfulness judge: a local 7-8B 4-bit judge from a different model family, plus an NLI check, calibrated against human ratings. Resolves **#66**.
- **Experiments:** run A0 vs. A4 on dev, then error analysis and tuning, on dev only.
  - **Decision point:** if the graph doesn't beat the baseline, use A2/A3/A6 to find out why. A careful negative result is still reportable.
- **Paper:** #52 draft the intro, dataset and method sections.

### Stage 8: Frozen system (M4)

- Tag the code, KG and prompts. Only then unlock the test split.
- #44 ablations A0-A7 on test (resolves **#63**):

  | ID | System |
  |---|---|
  | A0 | dense RAG |
  | A1 | BM25 + dense |
  | A2 | graph only |
  | A3 | no table metrics |
  | A4 | full system |
  | A5 | no routing |
  | A6 | hand-corrected KG |
  | A7 | 1.5B vs. 3B |

- #45 statistics and error analysis: paired bootstrap CIs, McNemar's test, breakdown by question type and failure mode.
- #46 human evaluation: 50-100 test questions, 2-3 blind raters (**you and teammates**); report agreement and judge-human correlation.
- Reproduce end to end on a fresh T4 from `manifest.csv`; results must match the `RunRecord`.

### Stage 9: Release (M5)

- #49 demo: live on a T4, plus a cached mode that needs no GPU; test it on 10 unseen questions.
- #53 dataset card and licence review: what can be published, given FBR's terms and SECP's `ai-train=no`. Resolves **#73**.
- #54 final paper: results and limitations, every number traced to a `RunRecord`. Resolves **#72** (describe the agent design accurately).
- Close the epics #74-#82; publish the paper, dataset (what the licences allow), code and demo.

## Waiting on the user

| Item | Blocks | Status |
|---|---|---|
| Post the drafted comments on #14/#55/#60 (`reports/phase1_findings.md` section 7) | Nothing; record-keeping only | Optional |
| CI workflow is at `ds_project/agentic-graphrag-pk-finreg-main/.github/workflows/ci.yml` in the remote repo, not at the repo root, so GitHub Actions probably doesn't run | "CI must pass before merging" | Not fixed; needs a decision on repo layout |
| Confirm the Kaggle dataset is **private** and shared with teammates | FBR terms of use (no republishing) | Link in README; privacy not checked by the agent |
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
- **Git (user's instruction, 2026-11-09):** the agent commits on local branches only. It never pushes, opens PRs, merges, or creates or comments on issues; it gives the user the commands instead. Commit messages still reference issues (`Refs #N` / `Closes #N`), and carry **no Co-Authored-By: Claude or other Claude attribution**.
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
