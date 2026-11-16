# Handoff

**Last updated:** 2026-11-16. Update this file at the end of each work session.

**When the user says "continue", start at [Next task](#next-task) without asking what to do.** Check
[Waiting on the user](#waiting-on-the-user) first, but don't stop for it unless the task needs that item.

## Project state

- **Repo:** https://github.com/ayeshayyyy/agentic-graphrag-pk-finreg (private).
  - `main`: Phase 1 (cleaning, EDA, preprocessing; PRs #83-#86).
  - **`done`** (pushed 2026-11-16 at the user's request): everything built so far. Local `stage3-complete` = `done`.
    No PR opened yet.
- **Plan:** `PROJECT_PLAN.md`. **Backlog:** GitHub issues (`.github/issues.yml`).
- **All code for Stages 3-9 is written and tested.** What is left to finish the project is GPU runs, human work
  (documents, annotation, QA, ratings), and the experiments/paper that use their outputs. See
  [Roadmap to the end](#roadmap-to-the-end).

| Area | Code | Status |
|---|---|---|
| Parsing #15, tables #16, chunking #17 | `src/ingest/{structure,bank_tables,chunk,parse,tokens}.py` | **Done, measured** |
| KG ontology #21 | `docs/ontology.md` | **Done** |
| Rule KG #23, canonicalisation #26, build #27 | `src/kg/{rules,aliases,build,graph}.py` | **Done**; LLM facts merge when GPU job 2 returns |
| LLM extraction #24, bake-off #25 | `src/kg/llm_extract.py`, `gpu/01_kg_extraction.ipynb` | Code done; **GPU run pending** |
| Gold extraction set #22 | `data/kg/gold_template.jsonl` (30 chunks; ids in `gold_sample_ids.txt`) | **Annotation pending** |
| Retrieval (FAISS, BM25, hybrid) | `src/retrieval/index.py` | **Done** |
| Agents #28-#33 | `src/agents/{query,traverse,answer,flow}.py` (LangGraph) | **Done** |
| Baselines #34, #35 | A0/A1 in `src/agents/flow.py` | **Done** |
| Evaluation #41, #42, stats #45 | `src/evaluation/{evaluate,metrics,stats}.py` | **Done** |
| Judge #43 | `src/evaluation/judge.py`, `gpu/03_judge.ipynb` | Code done; **GPU run pending** |
| Demo #47-#49 | `app/app.py`, `gpu/04_demo.ipynb` | **Done** (cached + live); cache filled after GPU job 3 |
| Seed slice #19 | `data/seed/qa_seed.jsonl` (20 items, quotes verified) | **Done** |
| T4 spike #20 | `gpu/00_t4_spike.ipynb`, `docs/infra.md` | **GPU run pending** |
| QA tooling #36-#40 | `docs/qa_annotation_guide.md`, `scripts/qa_tools.py` | Tooling done; **authoring pending** |
| Paper #50-#54 | `paper/draft.md` | Dataset/method drafted; related work, results, limitations to write |
| Corpus list #13 | `docs/corpus.md` | Draft; SBP/SECP slots open |

**Tests:** 64 passing, ruff clean (`src tests scripts app`).

### Measured so far

- **Parse** (`reports/parse_report.json`): 13,893 units, 4,703 parents (≤800 tokens), 6,460 children (≤450
  bge-small tokens, 0 over), 11,182 bank MetricTuples.
- **Parse accuracy** (`reports/parse_accuracy.md`): section labels 39/40 on a 10-page-per-family sample;
  11,182/11,182 table values verbatim on their PDF page.
- **Rule KG** (`reports/kg_stats.json`): 13,077 nodes, 14,993 edges (324 AMENDS, 8 SUPERSEDES), 0 without provenance.
- **Seed, retrieval only** (evidence recall; 1,500-token budget, 6 blocks): A0 0.667 · A1 0.833 · A2 0.722 ·
  A3 0.722 · A4 0.722 · A5 0.778.
- **Seed, CPU generation (Ollama qwen2.5:1.5b)**, `data/runs/A0_seed_ollama-qwen2.5-1.5b/run.json`:
  A0 kf_all **0.389** (7/18), evidence recall 0.667, citation valid 0.55, citation support 0.50, abstained on
  0/2 unanswerable, p50 latency 36 s. By type: fee_lookup 3/9, provision 2/3, definition 1/1, exception 1/2,
  amendment 0/2, temporal 0/1.
  **A4** (`data/runs/A4_seed_ollama-qwen2.5-1.5b/run.json`): kf_all **0.500** (9/18 — 10 "ok" items counting one
  correct abstention), key-fact recall 0.546, evidence recall 0.722, citation valid 0.70, abstained on 1/2
  unanswerable. By type: fee_lookup 6/9 (A0 3/9), temporal 1/1 (A0 0/1), definition 0/1 (A0 1/1),
  exception 0/2 (A0 1/2), amendment 0/2 both.
  **A0 vs A4:** +0.111 kf_all, bootstrap 95% CI [-0.167, 0.389], McNemar p = 0.69 (A4 wins 4, A0 wins 2):
  **not significant on 18 items.** Direction: graph helps fee lookups (table metrics) and period comparison;
  it loses the definition (graph linker misses s.2(37)) and exceptions. Amendment questions fail for both.
- Main failure seen: the 1.5B model picks the wrong row from fee tables full of similar amounts (the value
  is a real fee from the cited block, so the validator can't catch it), and it never abstains on unanswerable
  questions. 20 items are far too few to conclude anything.

Prompt bugs found and fixed this session (keep in mind when changing `src/agents/answer.py`): small models
can't copy long chunk ids (now numbered block labels mapped back to ids), and they copy any example sentence in
the prompt (now no example; the validator also checks that 60% of answer words occur in the cited blocks).

## Next task

1. CPU seed runs for A0 and A4 are done and pushed to `done`; demo cache filled from A4
   (`data/demo/cached_answers.jsonl`, git-ignored). Seed items are for smoke tests only: **don't tune on them.**
2. Handle whichever inputs have arrived, in the order of [When inputs arrive](#when-inputs-arrive).
3. Agent-side items open regardless of inputs: #10 Meezan dead links, #11 more bank adapters (product terms such
   as account opening and loan rescheduling, not only fees), #50/#51 related work with verified references and a
   novelty search log. If abstention on unanswerable items stays at 0 after the GPU seed run, add an
   abstention gate (e.g. abstain when coverage gaps remain after the fallback) and measure it on dev only.

## When inputs arrive

1. **`kg_extraction_out.zip` (GPU job 2):** unzip into `data/kg/`; `python -m kg.build` (merges
   `llm_extractions.jsonl`, remaps chunk ids by text hash, writes `merge_proposals.csv`, `core_entities.csv`);
   report the bake-off from `bakeoff_summary.json`; rebuild index/bundle (`bash scripts/rebuild_all.sh` is not
   needed unless parsing changed: `python -m kg.build && python scripts/make_gpu_bundle.py`).
2. **`gold_extraction.jsonl` (#22):** `python -c "from kg.llm_extract import score_against_gold ..."` on each
   `bakeoff_*.jsonl`; pick the extraction model; record triple precision/recall (#27) in the paper.
3. **`t4_spike_results.json` (GPU job 1):** fill `docs/infra.md`; pin the reported versions in the notebooks' pip
   cells (`scripts/build_gpu_notebooks.py`, then regenerate).
4. **`answers_out.zip` seed (GPU job 3):** unzip into `data/runs/`; `python -m evaluation.stats --table data/runs/*_seed_hf-*`;
   compare with the CPU run; cache demo answers from the HF A4 run. **That closes M1.**
5. **SBP/SECP PDFs (#7/#8):** `ingest.scrape --manual-import` → `ingest.triage` → `ingest.ocr --workers 6` →
   `ingest.clean` → `bash scripts/rebuild_all.sh` → `scripts/check_parse.py sample` on the new family (extend
   `structure.py` if circular numbering differs; add an SBP family to `FAMILIES`) → re-execute notebooks 01-03 →
   refresh `reports/phase1_findings.md`, README, `docs/corpus.md` → re-run GPU job 2 on the new chunks only
   (resume skips the rest).
6. **QA CSV (#37/#38):** `qa_tools.py from-csv` → `check` → reviewer CSVs → `kappa` (#39) → gold paths pass (#40)
   → `split`; commit `data/qa/dev.jsonl` and `data/qa/test.sha256` (not test.jsonl content if licences forbid; decide with #53).
7. **Judge outputs (GPU job 4) + human ratings CSV (#46):** `python -m evaluation.judge --calibrate data/eval/human_ratings.csv`.

## Roadmap to the end

Every remaining step, in order. **U** = the user / teammates, **G** = a GPU notebook the user runs,
**A** = the agent.

### Stage A — finish M1 (walking skeleton)
- [ ] A: A4 seed CPU run committed (Next task 1).
- [x] G: job 1 `00_t4_spike` → `docs/infra.md` (#20), incl. the Granite 8B judge (5.6 GB peak, ~17 min first download).
- [ ] G: job 3 `02_answers` `SPLIT="seed"` (A0, A1, A4) → A records the first GPU RunRecords.
- [ ] U: push/PR `done` → `main`; move CI to the repo root so it runs (layout decision); confirm Kaggle datasets are private.
- **Done when:** a seed question gets a cited answer from the graph system and the baseline on GPU, both scored, shown in the demo.

### Stage B — finish the corpus (M2, WS-A)
- [ ] U: **SBP (#7) and SECP (#8) manual downloads** into `data/inbox/` with `inbox.csv` — highest priority.
- [ ] A: ingest, parse-check the new families, rebuild, refresh Phase 1 reports (When inputs 5).
- [ ] A: #10 Meezan dead links; #11 2-3 more bank adapters with product terms.
- [ ] U + A: #13 final 15-20 document list with reasons in `docs/corpus.md`; update the Kaggle raw dataset.

### Stage C — full KG (M2, WS-B)
- [ ] U: annotate the 30 gold chunks (#22).
- [ ] G: job 2 `01_kg_extraction` (bake-off + full extraction; rerun on new SBP/SECP chunks).
- [ ] A: merge LLM facts, score the bake-off (#25), triple P/R (#27).
- [ ] U: review the top-100 entity merges (`merge_proposals.csv` → `merge_review.csv`, #26).
- [ ] U + A (optional, for A6): hand-correct the KG on a slice → `data/kg/kg_corrected.json`.

### Stage D — QA benchmark (WS-E) — start now, it is the slowest
- [ ] U: pilot 30 questions + second reviewer → kappa (#36, #37).
- [ ] U: scale to 300-500 questions, ~10% unanswerable (#38); second reviewer on every item (#39).
- [ ] U: gold paths in a separate pass (#40). A: stratified split, lock test.

### Stage E — dev results (M3)
- [ ] G: job 3 `SPLIT="dev"`, systems A0, A1, A4 (+A2, A3, A5 for analysis).
- [ ] G: job 4 `03_judge` on the dev runs.
- [ ] A: error analysis (`evaluation.stats`), tuning on dev only (traversal weights, coverage thresholds,
  abstention gate, budget), re-run dev. Decision point: if A4 doesn't beat A0/A1, use A2/A3/A6 to explain why.
- [ ] A: paper intro, dataset, method sections (#52).

### Stage F — frozen system and test (M4)
- [ ] A: tag code + KG + prompts (`git tag m4-freeze`), rebuild the bundle from the tag.
- [ ] G: job 3 `SPLIT="test"`, `UNLOCK_TEST=True`, A0-A7 (A7 with the 3B generator); job 4 judge on all test runs.
- [ ] A: #44 ablation table, #45 bootstrap CIs + McNemar + failure modes.
- [ ] U: #46 human evaluation, 50-100 test questions, 2-3 blind raters → A: agreement, judge-human correlation.
- [ ] G + A: reproduce end to end on a fresh T4 from the tag; results must match the RunRecords.

### Stage G — release (M5)
- [ ] G: job 5 `04_demo` live; A: cached mode filled from test answers; test on 10 unseen questions (#49).
- [ ] U + A: #53 dataset card and licence review (FBR terms, SECP `ai-train=no`): what can be published.
- [ ] A: #54 final paper — results, limitations, every number traced to a RunRecord; resolve #69-#72.
- [ ] U: close epics #74-#82; publish paper, dataset (as licences allow), code and demo.

Proposal-fix issues already resolved in code (close when the PR merges): #55 (chunk size), #56-#59 (ontology),
#60 (OCR), #61 (no free-form LLM parsing), #64 (evidence recall for all systems), #65 (key facts),
#66 (8B judge + NLI). Resolved by human work: #62 (QA authors without KG), #63 (ablations), #67, #68.

## Waiting on the user

| Item | Blocks | Status |
|---|---|---|
| Download SBP documents by hand (#7) | corpus, most example questions | **Highest priority** |
| Download SECP documents by hand (#8) | cross-regulatory questions | Not done |
| QA authoring (#36-#40) | dev/test, all results | **Slowest task**, not started |
| Upload `dist/pkfinreg_bundle.zip` (latest, commit 393044a+) as a private Kaggle dataset | GPU jobs 2-5 | Not done |
| GPU job 1 (T4 spike) | infra notes | **Done** 2026-11-16 (`docs/infra.md`), incl. Granite 8B; only quotas not filled in |
| GPU job 2 (KG extraction, ~8 h with 3B, resumable), job 3 (seed answers) | LLM facts, M1 on GPU | Not done |
| Annotate `data/kg/gold_template.jsonl` (#22) | bake-off scoring | Not done |
| PR `done` → `main` | teammates, CI | branch pushed, no PR |
| CI workflow under `ds_project/...`, not the repo root | "CI must pass" | needs a layout decision |
| Confirm the Kaggle datasets are **private** | FBR terms | not checked by the agent |
| `gh auth refresh -s project` + `sync_issues.py` | project board | not done |
| GitHub usernames for Atika and Ibrahim | invites | not provided |

## Rules to keep following

- **Never work around a site refusal.** SBP and SECP refuse automated access: manual import only.
- **Don't train on SECP text** (`ai-train=no`).
- **Never commit raw PDFs or extracted text** (`pages.jsonl`, `units.jsonl`, `chunks.jsonl`, `metrics.jsonl`,
  `data/kg/*.json[l]`, `data/index/`, `data/runs/*/answers.jsonl`, `judge.jsonl`, `data/demo/`, `dist/`). All are
  git-ignored. The seed QA file holds short verified quotes; review with the licence check (#53).
- **QA authors never see the KG**; the test split stays locked until M4 (`evaluate` refuses `--split test`
  without `--unlock-test`).
- **Git:** commit on local branches; push only when the user asks (2026-11-16 they asked to push to `done`,
  including the seed results). Never open PRs, merge, or touch issues unless asked. Messages reference issues
  (`Refs #N`) and carry **no Co-Authored-By: Claude or other Claude attribution**.
- **The git root is `C:/sem7/ds`.** Stage only files inside `ds_project/agentic-graphrag-pk-finreg-main/`; never
  `assignment-1/`, `netflix_titles.csv`, `phase1_submission.zip`. Phase 1 notebooks show re-run timestamp diffs
  only; leave them unstaged.
- **Memory:** the machine has 14.7 GB and often < 2 GB free. Run one Ollama evaluation at a time; if Claude Code
  reaps a background job for memory, don't restart it unasked, and check for orphaned `python.exe`
  `evaluation.evaluate` processes (stop only those, by PID).

## Environment notes

- GitHub account `ayeshayyyy` (local git config; `gh` logged in). `gh` may need `export PATH="$PATH:/c/Program Files/GitHub CLI"`.
- Python: `.venv/Scripts/python` (3.13). `pip install -r requirements.txt && pip install -e ".[dev]"`. torch is the CPU wheel.
- Run: `.venv/Scripts/python -m pytest -q`, `.venv/Scripts/ruff check src tests scripts app`.
- Ollama runs locally with `qwen2.5:1.5b` (`--llm ollama:qwen2.5:1.5b`, ~5-80 s per answer, p50 36 s).
- `PYTHONIOENCODING=utf-8` before printing document text. Write files with Write/Edit, not heredocs, when they
  contain `\n`/`\u` escapes. Don't name scratch scripts after stdlib modules.
- Notebooks in `gpu/` are generated: edit `scripts/build_gpu_notebooks.py` / `build_gpu_spike.py` and rerun them.
- Full rebuild (`scripts/rebuild_all.sh`) ~25 min on CPU (parse ~10, index ~12). The bundle must be rebuilt
  (`scripts/make_gpu_bundle.py`) after any code change the GPU notebooks use.
