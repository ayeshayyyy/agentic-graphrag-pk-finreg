# Handoff

**Last updated:** 2026-11-16. Update this file at the end of each work session.

**When the user says "continue", start at [Next task](#next-task) without asking what to do.** Check
[Waiting on the user](#waiting-on-the-user) first, but don't stop for it unless the task needs that item.

## Project state

- **Repo:** https://github.com/ayeshayyyy/agentic-graphrag-pk-finreg (private). Work is on local branch
  **`stage3-complete`** (not pushed; the user pushes).
- **Plan:** `PROJECT_PLAN.md`. **Backlog:** GitHub issues (`.github/issues.yml`).
- **Phase 1 (cleaning, EDA, preprocessing):** merged into `main` (PRs #83-#86).
- **Built on `stage3-complete` (2026-11-16): all code for Stages 3-9.** What is left is GPU runs (the user),
  human annotation (the user and teammates), and re-running the CPU pipeline when new data or GPU outputs arrive.

| Area | Code | Status |
|---|---|---|
| Parsing #15, tables #16, chunking #17 | `src/ingest/{structure,bank_tables,chunk,parse,tokens}.py` | Done, measured (see below) |
| KG ontology #21 | `docs/ontology.md` | Done |
| Rule KG #23, canonicalisation #26, build #27 | `src/kg/{rules,aliases,build,graph}.py` | Done; LLM facts merge when job 2 output arrives |
| LLM extraction #24, bake-off #25 | `src/kg/llm_extract.py`, `gpu/01_kg_extraction.ipynb` | Code done; **GPU run pending (user)** |
| Gold extraction set #22 | `data/kg/gold_template.jsonl` (30 chunks, ids in `gold_sample_ids.txt`) | **Annotation pending (user/teammates)** |
| Retrieval (FAISS, BM25, hybrid) | `src/retrieval/index.py` | Done |
| Agents #28-#33 | `src/agents/{query,traverse,answer,flow}.py` (LangGraph) | Done |
| Baselines #34, #35 | `SYSTEMS` A0/A1 in `src/agents/flow.py` | Done |
| Evaluation #41, #42, stats #45 | `src/evaluation/{evaluate,metrics,stats}.py` | Done |
| Judge #43 | `src/evaluation/judge.py`, `gpu/03_judge.ipynb` | Code done; **GPU run pending** |
| Demo #47-#49 | `app/app.py`, `gpu/04_demo.ipynb` | Done (cached + live) |
| Seed slice #19 | `data/seed/qa_seed.jsonl` (20 items, quotes verified) | Done |
| T4 spike #20 | `gpu/00_t4_spike.ipynb`, `docs/infra.md` | **GPU run pending** |
| QA tooling #36-#40 | `docs/qa_annotation_guide.md`, `scripts/qa_tools.py` | Tooling done; **authoring pending (humans)** |
| Paper #52/#54 | `paper/draft.md` | Dataset/method drafted; related work needs verified refs (#50) |
| Corpus list #13 | `docs/corpus.md` | Draft; SBP/SECP slots open |

**Tests:** 64 passing, ruff clean (`src tests scripts app`).

### Measured (fill in at session end)

- **Parse** (`reports/parse_report.json`): 13,893 units, 4,703 parents (≤800 tokens), 6,460 children (≤450
  bge-small tokens, 0 over), 11,182 bank MetricTuples.
- **Accuracy** (`reports/parse_accuracy.md`): section labels 39/40 on a 10-page-per-family sample;
  11,182/11,182 table values verbatim on their PDF page.
- **Rule KG** (`reports/kg_stats.json`): 13,077 nodes, 14,993 edges (incl. 324 AMENDS, 8 SUPERSEDES), 0 edges
  without provenance. No LLM facts yet.
- **Seed retrieval-only evidence recall** (`data/runs/*_seed_canned_retrieval/run.json`, 1,500-token budget, 6 blocks):
  A0 0.667 · A1 0.833 · A2 0.722 · A3 0.722 · A4 0.722 · A5 0.778. Graph systems miss the definition item
  (s.2(37)); dense misses the temporal comparison. 18 answerable items: too few to conclude anything.
- **Generation on CPU (Ollama qwen2.5:1.5b) is not yet measured.** Two prompt bugs were found and fixed
  (models can't copy long chunk ids → numbered block labels; a placeholder example made the model output
  citations only → a neutral example sentence). The last fix (commit after cfbe426) has unit tests but no live
  run: the seed run was stopped because the machine ran low on memory (~1.7 GB free with other apps open).
  **First thing next session:** `bash scripts/run_seed_cpu.sh` when memory allows (A0 + A4, ~1 h), or use GPU job 3.
  Check that answers are full sentences with `[chunk_id]` citations; if a 1.5B model still emits citation-only
  answers, consider letting the validator fail them to abstention.

## GPU jobs (the user runs these; full table in `gpu/README.md`)

1. `gpu/00_t4_spike.ipynb` — standalone. Output `t4_spike_results.json` → `docs/infra/`. Then fill `docs/infra.md`.
2. `gpu/01_kg_extraction.ipynb` — needs `dist/pkfinreg_bundle.zip` as a **private** Kaggle dataset or Colab upload.
   Output `kg_extraction_out.zip` → unzip into `data/kg/`.
3. `gpu/02_answers.ipynb` with `SPLIT="seed"` — M1 smoke run on GPU. Later `SPLIT="dev"`; `SPLIT="test"` only at M4.
4. `gpu/03_judge.ipynb` — after any answers run.
5. `gpu/04_demo.ipynb` — presentation.

The bundle carries chunk text: never public. Rebuild it with `bash scripts/rebuild_all.sh` whenever parsing,
KG or index change, and tell the user to upload a new dataset version.

## Next task

When GPU outputs or new documents arrive, in this order:

1. **`kg_extraction_out.zip` arrives:** unzip into `data/kg/`; `python -m kg.build` (merges `llm_extractions.jsonl`,
   remaps chunk ids by text hash, writes `merge_proposals.csv` and `core_entities.csv`); report the bake-off from
   `bakeoff_summary.json`; once `data/kg/gold_extraction.jsonl` exists, score with
   `python -m kg.llm_extract --gold data/kg/gold_extraction.jsonl` (or `score_against_gold` on the bake-off files) and
   record precision/recall in `reports/kg_stats.json` / the paper. Rebuild the bundle.
2. **`t4_spike_results.json` arrives:** fill `docs/infra.md`; pin the library versions it reports in the notebooks' pip cells.
3. **`answers_out.zip` (seed) arrives:** unzip into `data/runs/`; `python -m evaluation.stats --table data/runs/*_seed_hf-*`;
   `python scripts/cache_demo_answers.py data/runs/A4_seed_hf-*`. That closes M1.
4. **SBP/SECP PDFs arrive (#7/#8):** `ingest.scrape --manual-import` → `ingest.triage` → `ingest.ocr --workers 6` →
   `ingest.clean` → `bash scripts/rebuild_all.sh` → check `scripts/check_parse.py sample` on the new family and
   extend `structure.py` if SBP circular numbering differs → re-execute notebooks 01-03, refresh
   `reports/phase1_findings.md`, README numbers, `docs/corpus.md`.
5. **QA CSV arrives:** `qa_tools.py from-csv` → `check` → `kappa` → `split`; commit `data/qa/test.sha256`.
   Then dev runs (job 3 with `SPLIT="dev"`), error analysis with `evaluation.stats`, tuning **on dev only**.
6. **M4:** tag code + KG + prompts, then test runs A0-A7, judge, stats, human eval (#46), repro on a fresh T4, paper results.

Agent-side items still open regardless of inputs: #10 Meezan dead links, #11 more bank adapters (product
terms, not only fees), #50/#51 related work with verified references.

## Waiting on the user

| Item | Blocks | Status |
|---|---|---|
| Run GPU job 1 (T4 spike) | `docs/infra.md`, version pins | Not done |
| Upload `dist/pkfinreg_bundle.zip` privately and run GPU job 2 (KG extraction) | LLM facts in the KG, bake-off result | Not done |
| Run GPU job 3 (`02_answers`, seed) | M1 on GPU | Not done |
| Annotate `data/kg/gold_template.jsonl` → `gold_extraction.jsonl` (#22) | bake-off scoring, triple P/R | Not done |
| Download SBP documents by hand (#7) | corpus, most example questions | Not done, **highest priority** |
| Download SECP documents by hand (#8) | cross-regulatory questions | Not done |
| QA authoring (#36-#40) per `docs/qa_annotation_guide.md` | dev/test, all results | Not started, **slowest task** |
| Review `data/kg/merge_proposals.csv` / `core_entities.csv` (core 100, #26) | canonicalisation | after job 2 |
| Push `stage3-complete` and open the PR | CI, teammates | commands below |
| CI workflow sits under `ds_project/...`, not the repo root | "CI must pass before merging" | needs a layout decision |
| Confirm the Kaggle datasets are **private** | FBR terms | not checked by the agent |
| `gh auth refresh -s project` + `sync_issues.py` | project board | not done |
| GitHub usernames for Atika and Ibrahim | invites | not provided |

Push commands for the user:

```
cd C:/sem7/ds
git push -u origin stage3-complete
gh pr create --base main --head stage3-complete --title "Stages 3-9: parsing, KG, agents, evaluation, GPU notebooks"
```

## Rules to keep following

- **Never work around a site refusal.** SBP and SECP refuse automated access: manual import only.
- **Don't train on SECP text** (`ai-train=no`).
- **Never commit raw PDFs or extracted text** (`pages.jsonl`, `units.jsonl`, `chunks.jsonl`, `metrics.jsonl`,
  `data/kg/*.json[l]`, `data/index/`, `data/runs/*/answers.jsonl`, `dist/`). All are git-ignored. The seed QA
  file holds short verified quotes; review that with the licence check (#53).
- **QA authors never see the KG**; the test split stays locked until M4 (`evaluate` refuses `--split test`
  without `--unlock-test`).
- **Git:** commit on local branches only; never push, open PRs, merge, or touch issues. Messages reference issues
  (`Refs #N`) and carry **no Co-Authored-By: Claude or other Claude attribution**.
- **The git root is `C:/sem7/ds`.** Stage only files inside `ds_project/agentic-graphrag-pk-finreg-main/`; never
  `assignment-1/`, `netflix_titles.csv`, `phase1_submission.zip`. Phase 1 notebooks show re-run timestamp diffs
  only; leave them unstaged.

## Environment notes

- GitHub account must be `ayeshayyyy` (local git config). `gh` may need `export PATH="$PATH:/c/Program Files/GitHub CLI"`.
- Python: `.venv/Scripts/python` (3.13). `pip install -r requirements.txt && pip install -e ".[dev]"`.
  torch is the CPU wheel locally.
- Run: `.venv/Scripts/python -m pytest -q`, `.venv/Scripts/ruff check src tests scripts app`.
- Ollama runs locally with `qwen2.5:1.5b` (CPU smoke tests: `--llm ollama:qwen2.5:1.5b`, ~20-60 s per answer).
- `PYTHONIOENCODING=utf-8` before printing document text. Write files with Write/Edit, not heredocs, when they
  contain `\n`/`\u` escapes (Bash mangles them). Don't name scratch scripts after stdlib modules.
- Notebooks in `gpu/` are generated: edit `scripts/build_gpu_notebooks.py` / `build_gpu_spike.py` and rerun them.
- A full rebuild (`scripts/rebuild_all.sh`) takes ~25 min on CPU (parse ~10, index ~12).
