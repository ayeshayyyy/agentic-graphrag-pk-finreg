# Project Plan: Agentic GraphRAG for Pakistani Financial Regulations

## Context

`D:\ds` holds only `DS-ProjectProposal.pdf`: no code, data or timeline yet. The proposal describes a low-resource Agentic GraphRAG system for multi-hop compliance QA over SBP / SECP / FBR regulations and bank policies, compared with chunk-based RAG on free T4 GPUs using 1-3B models and no paid APIs.

This plan covers the entire project with no deadline. It has two priorities:

1. **Real data comes first.** The first build is real scrapers that collect the actual regulatory documents (section 3).
2. **Everything lives on GitHub.** Issues, milestones and a board are created and pushed along with the code, so all parts can run at once (section 4).

To keep **several parts moving at the same time**, shared data contracts are frozen early, and a small seed slice of the first real scraped documents gives every workstream something real to build against.

**Deliverables (from the proposal):** working demo, KG + QA benchmark dataset, clean codebase, paper-ready report.

### Assumptions (defaults, change any of them)

| Topic | Default used in this plan |
|---|---|
| Deadline | None. Work is sequenced by dependency and sized S/M/L, not dated |
| QA validation | Team and peers with double annotation. Call it "peer-validated" unless a real expert reviews it; any expert time goes to a sample of the test set |
| Bank documents | Public material only (schedules of charges, product terms). Real internal manuals are an optional extra, subject to a redistribution check |
| Fine-tuning | None in the core project. QLoRA on the extractor is a stretch goal, and SECP text is excluded from it (see section 3) |
| GitHub repo | **Private**, on the account you log in with, named `agentic-graphrag-pk-finreg`. It can be renamed or made public later |
| Raw PDFs | Not committed to git. The repo holds the manifest and hashes; the PDFs go to a private Drive folder or Kaggle Dataset |

---

## 1. Changes needed to the proposal

These are problems found while reading the proposal. The plan already includes each fix.

**Would break the system**
- **Chunk size exceeds the embedder limit.** bge-small-en-v1.5 takes 512 tokens, so 600-800 token chunks get silently truncated. Fix: embed child chunks of up to ~450 tokens, and pass the 600-800 token parent section to the LLM.
- **The schema can't express its own relations.** `GOVERNED_BY` has no target node type because there is no Regulation or Provision node. Fix: add `Regulator`, `Regulation` and `Provision` nodes.
- **"Document" means two things.** Rename the node for things like CNIC and NTN to `RequiredDocument`, keeping it separate from source PDFs.
- **Edges have no provenance.** Citations like `[SBP PR-SME, Sec 3.1]` are impossible unless every edge stores its source chunk, section and page.
- **Amendments are not modelled.** Regulations are changed by later circulars and Finance Acts. Fix: add `AMENDS` / `SUPERSEDES` edges plus `effective_date` and `status`, and state a corpus snapshot date.
- **pdfplumber can't read scanned PDFs.** Some older circulars may be scans. Fix: detect pages with no text layer and route them to OCR (Tesseract).
- **JSON mode is not built into `transformers`.** Use constrained decoding (Outlines or vLLM guided JSON).

**Would weaken the research claims**
- **Benchmark circularity.** If gold paths come from the KG, the benchmark favours the graph system. Fix: write questions and gold evidence from the source documents, by people who have not seen the KG.
- **One baseline can't answer RQ1.** Beating dense RAG doesn't show which part helped. Fix: add the ablations in WS-F.
- **Path correctness applies only to the graph system.** Fix: add section-level evidence recall, which works for both systems.
- **Exact match suits long answers poorly.** Fix: score each answer against a list of required key facts, and score numbers separately.
- **A 1-3B judge is not reliable for faithfulness.** Fix: run a local 7-8B 4-bit judge from a different model family than the generator, add an NLI cross-check, and calibrate against human ratings. This is still free. The 1-3B limit stays on the system itself; the paper should state the exception.
- **The 70/15/15 split has nothing to train.** `peft` is listed but no training step exists, and 15% of 300-500 is only 45-75 test questions. Fix: 30% dev / 70% test.
- **No unanswerable questions.** Add ~10% so hallucination and abstention can be measured.

**Writing and consistency**
- Leftover citation debris such as `aclanthology+3` and `ecai25doctoralconsortium.github` must become real references.
- Verify that each named system exists and says what is claimed (FinSage, FinDER, FinanceBench, AgentRAG, CARAG, FinDebate).
- Back up "first" and "no existing work" with a documented search, or soften them. Avoid "dramatically" and "significantly" until results exist.
- The risk table caps agents at a 2-step decision tree, which is close to a fixed pipeline. Describe it accurately and measure whether the routing helps (ablation A5).
- Section 7.1 says documents are public but includes internal manuals. Resolved by the bank documents default above.

---

## 2. Parallel structure

```
        GitHub setup -> scrapers (WS-A) -> seed slice + contracts (WS-0)
                                     |
   ┌────────┬────────┬───────────┬───┴─────┬────────┬────────┬────────┐
  WS-A     WS-B     WS-C        WS-D      WS-E     WS-F     WS-G     WS-H
  Corpus   KG       Agents +    Baseline  QA       Eval     Demo     Paper
  + parse  build    synthesis   RAG       bench    harness  UI       + lit
   |        ^        ^           ^         ^        ^
   └────────┴────────┴───────────┘         |        |
     full corpus replaces the seed slice   |        |
   WS-A corpus list ───────────────────────┘        |
   all systems + benchmark ─────────────────────────┘  -> full experiments
```

| Workstream | Size | Can start | Works against until upstream lands | Real dependency |
|---|---|---|---|---|
| WS-A Corpus + parsing | L | **First** (section 3) | n/a | GitHub setup only |
| WS-0 Foundations | S | Contracts now; seed slice after the first scraped documents | n/a | First real documents. **Blocks WS-B to WS-G** |
| WS-B KG construction | L | After WS-0 | Seed slice chunks | WS-A for the real run |
| WS-C Agents + synthesis | L | After WS-0 | Hand-built seed KG | WS-B for the real run |
| WS-D Baseline RAG | S | After WS-0 | Seed slice chunks | WS-A for the real run |
| WS-E QA benchmark | L | Once the first documents are collected | n/a | WS-A document list only, **never the KG** |
| WS-F Evaluation harness | M | After WS-0 | Seed QA + sample run outputs | WS-C, WS-D, WS-E for real numbers |
| WS-G Demo UI | M | After WS-0 | Canned `Answer` JSON | WS-C for live answers |
| WS-H Literature + paper | M | Now | n/a | WS-F for results sections |

**Longest chain:** WS-A → WS-B → WS-C → full experiments → paper. Prioritise it.
**Slowest human task:** WS-E. It needs no code, so start it early and run it alongside everything else.

**Suggested lanes for three people (or one person rotating):**
- Lane 1, Data: WS-A, then WS-E
- Lane 2, Graph: WS-B, then WS-C
- Lane 3, Evaluation: WS-D, WS-F, WS-G
- Shared: WS-H, plus everyone writes and cross-checks QA pairs

Each workstream owns its own directory, so branches rarely conflict.

---

## 3. Start here: real data scrapers

### What the sites allow (checked 5 Nov 2026)

| Source | Result of a read-only check | Approach |
|---|---|---|
| **FBR** | Loads. Static HTML lists, no robots file. PDFs sit on mixed hosts (`www.fbr.gov.pk`, `download1.fbr.gov.pk`, `/Downloads/?id=N&Type=...`). Wrong URLs return HTTP 200 with "Page does not Exist" | Build first. Read `/Term-of-Use/544` before bulk runs |
| **HBL** | Loads, `robots.txt` allows all. PDF links are in the page markup, semi-annual files | Build first. Example URLs still need confirming |
| **Meezan Bank** | Loads, robots blocks only `/wp-admin/`. Predictable names: `SOC-{ENG\|URDU}-{Jan-Jun\|Jul-Dec}-{YYYY}.pdf` | Build first |
| **SBP** | **HTTP 403, even on `robots.txt`.** Confirmed with an honest client from this machine | Manual download |
| **SECP** | **HTTP 403 on content pages.** Confirmed with an honest client. `robots.txt` says `ai-train=no, use=reference` and disallows `ClaudeBot`, `GPTBot` and others | Manual download; no training on this text |

**Status:** 26 documents collected and verified from FBR, HBL and Meezan. See `docs/data_sources.md` for known issues.

**SBP is the biggest risk in the project**, because most of the proposal's example questions rest on the Prudential Regulations. Its manual download is the top data task (`docs/manual_download.md`).

### Access rules

- Use an honest User-Agent naming the project and repo URL. No personal email.
- Obey `robots.txt`, and limit each host to about one request every few seconds.
- **On a 403, 429 or captcha, stop and report.** No spoofed browsers, proxy rotation, or Cloudflare bypass. A site refusing automation is a decision to respect.
- Read each site's terms before bulk runs and record them in `licence_note`.
- Only public documents.

### Fallback for blocked sites

The corpus is only 15-20 documents, so blocked sources are still workable. A team member opens the public pages in a normal browser, downloads the needed PDFs, and places them in `data/inbox/`. `manual_import` then hashes them and adds them to the manifest with `acquired_via=manual` and the source URL, so provenance stays the same as scraped files. If SBP or SECP also offer bulk access or respond to a request, prefer that.

### Scraper design (`src/ingest/scrapers/`)

- `base.py`: the shared polite client: robots check, per-host rate limit, retry with backoff, stop rules, and caching so reruns skip finished files
- `sources.py`: one adapter each for FBR, HBL and Meezan, plus more banks later. Each implements `discover()` and returns candidate documents. SBP and SECP have no adapter while they refuse access
- `manual_import.py`: the fallback above
- CLI: `python -m ingest.scrape --source fbr --dry-run`, where dry-run lists candidates without downloading

**Pipeline:** discover → filter (English, in scope) → download → verify → record in `data/raw/manifest.csv`

**Verify step:** check `%PDF` file header, minimum size and SHA-256. Reject HTML error pages and soft 404s, and drop duplicates found through mixed hosts.

**Manifest fields:** doc_id, regulator, title, source_url, listing_url, retrieved_at, sha256, version_date, doc_type, language, status, acquired_via, licence_note

### Order of work

1. `base.py`, `SourceDoc` contract, and the manifest.
2. One honest access test each for SBP and SECP from your own machine, to settle the approach above.
3. FBR adapter, targeting the Income Tax Ordinance, Finance Acts and relevant SROs and circulars.
4. HBL and Meezan adapters, then 2-3 more banks. Schedules of charges cover fees, but not loan rescheduling, so also look for public product terms.
5. SBP and SECP via adapters where access allows, otherwise manual import.
6. Curate the pool down to the 15-20 document corpus plus amending circulars.

**Tests:** adapters are tested on saved HTML samples, so CI never hits live sites. Live runs are manual and logged.

**Done when:** one command rebuilds the pool from the manifest, every file passes verification, and each regulator has its target documents with a recorded source.

---

## 4. GitHub workflow

**Setup (needs you):** `gh` isn't installed here. Install it, then log in, since only you can complete the login:
```
! winget install GitHub.cli
! gh auth login
! gh auth refresh -s project
```

**The first push contains everything together:** this plan as `PROJECT_PLAN.md`, the repo layout, `.gitignore`, CI, issue and PR templates, and the contracts. The GitHub structure is created at the same time:

| Item | Contents |
|---|---|
| **Milestones** | M0-M5 from section 7 |
| **Labels** | `ws:a-corpus` through `ws:h-paper`, `ws:0-foundations`, plus `type:task`, `type:bug`, `type:decision`, `priority:high`, `blocked` |
| **Epic issues** | One per workstream, with a checklist linking its tasks |
| **Task issues** | One per numbered step in this plan, each with its "Done when" as acceptance criteria and its dependencies. One issue per scraper adapter |
| **Project board** | Backlog, Ready, In progress, Review, Done |
| **Tracking issues** | One each for SBP access, SECP access, and every proposal fix from section 1 |

Issues are defined in `.github/issues.yml` and created by `scripts/sync_issues.py`, so the backlog is version-controlled and reruns won't create duplicates.

**Ongoing, so GitHub stays current with the code:**
- One branch per issue (`ws-a/12-fbr-adapter`), with commits pushed as work happens
- Each PR says `Closes #N`, which updates the issue and board automatically
- CI must pass before merging to `main`
- Plan changes go through PRs to `PROJECT_PLAN.md`, with matching issue updates

---

## 5. WS-0: Foundations

1. Repo layout below, Python env, a test runner, and CI that runs tests on the seed slice.
2. **Freeze the contracts** as Pydantic models in `src/contracts/`. After this, changes need agreement across workstreams:

| Contract | Key fields | Producer → consumer |
|---|---|---|
| `SourceDoc` | Manifest fields (section 3) | A → all |
| `Chunk` | chunk_id, parent_id, doc_id, section, pages, text, token_count | A → B, C, D |
| `MetricTuple` | entity, metric, value, unit, year_or_limit, source chunk/table/page | A → B |
| `Node` | node_id, type, canonical_name, aliases, properties | B → C, G |
| `Edge` | src, relation, dst, chunk_id, section, page, extractor, confidence, effective_date, logic_group | B → C, G |
| `QAItem` | qa_id, question, answer, key_facts, evidence_spans, gold_path, type, hops, answerable, split | E → F |
| `RetrievedContext` | paths, metrics, chunks, route_taken | C, D → synthesis, F |
| `Answer` | text, citations, evidence_subgraph, abstained, trace, latency_ms | C, D → F, G |

3. **Build the seed slice** in `data/seed/` from the first real scraped documents: 2-3 short excerpts, ~30-50 hand-made nodes, ~20 QA items, and sample `Answer` JSON. It is real data and doubles as the CI fixture. Keep these items out of the final test split.
4. **Infrastructure spike** on a real T4, recording results in `docs/infra.md`:
   - Do Qwen2.5-1.5B and a 3B model load in 4-bit with `float16` compute? (T4 has no bf16 support.)
   - Does constrained JSON decoding work, and at what throughput?
   - What are the current Colab and Kaggle quotas and session limits?
   - Check licences on the 3B options. Llama 3.2 is gated, and Qwen2.5-3B's licence differs from the 1.5B model's.

**Repo layout**
```
src/contracts/  ingest/  kg/  retrieval/  agents/  baseline/  evaluation/
app/            notebooks/   configs/   tests/   docs/   paper/
data/seed/  data/inbox/  data/raw/  data/processed/  data/kg/  data/qa/
```

Notebooks only call `src/` code. Sessions can die, so every long job saves progress to Drive, a Kaggle Dataset or the HF Hub and can resume.

**Done when:** the seed slice validates against the contracts, CI passes, and the T4 spike is recorded.

---

## 6. Workstreams

### WS-A: Corpus + parsing
1. Collect documents with the scrapers and manual import (section 3).
2. Curate the final 15-20: SBP Prudential Regulations (SME, Consumer, Corporate), SECP Companies Act excerpts and circulars, FBR Income Tax Ordinance excerpts, and public bank schedules of charges and product terms. Choose documents around the proposal's three example queries, so that cross-document questions are actually answerable.
3. Include the amending circulars for each regulation.
4. Page triage: text layer vs. scanned, with OCR fallback.
5. Structure-aware parsing with pdfplumber: headings, section numbers, clause nesting, page numbers. Strip headers and footers.
6. Table extraction into `MetricTuple`, with handling for merged cells and tables that span pages. Expect per-document-family rules.
7. Child and parent chunking per section 1.

**Done when:** all documents parse. On a sample of 10 pages per document family, section labels are correct. On hand-checked tables, metric values match the PDF exactly. Report the measured accuracy in the paper.

### WS-B: KG construction
1. Final ontology, in `docs/ontology.md`:
   - **Nodes:** Entity, Product, Condition, RequiredDocument, Metric, Regulator, Regulation, Provision
   - **Relations:** REQUIRES_DOC, CONDITIONED_ON, GOVERNED_BY, APPLIES_TO, EXCEPTED_IF, LIMIT_SET_TO, AMENDS, SUPERSEDES
   - `logic_group` on CONDITIONED_ON records "all of" vs. "any of" conditions
2. **Gold extraction set first:** hand-annotate ~30 chunks across regulators. It measures everything below.
3. Rule-based pass: tables → metric edges, section structure → Provision and Regulation nodes. These are reliable and need no LLM.
4. LLM extraction with constrained decoding and few-shot examples.
5. **Model bake-off** on the gold set: 1.5B vs. 3B, zero-shot vs. few-shot. Use the best one rather than assuming 1.5B.
6. Canonicalisation: normalise, match aliases from a hand-seeded dictionary, then use embedding similarity to propose merges. Review those merges by hand on the core 100 entities.
7. Store in NetworkX, saved as JSON. The graph is small and this avoids running a database on Colab, so FalkorDB and Neo4j are dropped from the core plan.

**Done when:** triple precision and recall are reported against the gold set, and every edge has provenance. Set the precision target after the bake-off, and if it is low, lean more on rules before moving on.

### WS-C: Agents + synthesis (LangGraph)
Flow: **Query Parser → Entity Linker → Graph Traversal → coverage check → (Vector Fallback) → Context Fusion → Synthesis → Citation Validator**

1. **Query Parser:** constrained output with intent and relations limited to fixed enums, which suits a small model.
2. **Entity Linker:** alias dictionary, then embedding search. String matching alone will miss paraphrases.
3. **Graph Traversal:** 2-3 hops, ranked and pruned. Hub nodes like "Bank" connect to almost everything, so penalise high-degree nodes and score paths by similarity to the question. Skip superseded edges.
4. **Coverage check:** rule-based score, with the threshold tuned on the dev split.
5. **Vector Fallback:** FAISS search over child chunks.
6. **Context Fusion:** fit paths, metrics and parent text into a fixed token budget.
7. **Synthesis:** step-by-step answer with citations, and an explicit abstain option.
8. **Citation Validator:** code, not an LLM. Each citation must exist in the context, and each number in the answer must appear there too. Allow one regeneration, then remove the bad claim or abstain.
9. Guards: at most one retry, a timeout per step, and a full trace in `Answer.trace`.

**Done when:** the seed QA set runs end to end with valid citations, and no query can loop or hang.

### WS-D: Baseline RAG
Dense FAISS retrieval over the same chunks, using the same generator, token budget and citation prompt. Build it well, since a weak baseline undermines the result. Add a BM25 + dense hybrid as the stronger baseline.

**Done when:** it outputs the same `Answer` contract through the same evaluation command.

### WS-E: QA benchmark
1. Annotation guide with examples, covering question types, hop counts and how to mark evidence.
2. Write 3-4 high-value question types first: document and condition, rescheduling and limits, cross-regulatory, plus unanswerable.
3. Pilot 30 questions, measure agreement, and fix the guide.
4. Scale to 300-500. Authors work from the source documents and have **no access to the KG**. A local LLM may draft questions, but humans must verify every item, and each item records how it was made.
5. Each item gets a second independent reviewer. Report agreement (Cohen's kappa) and resolve disagreements.
6. Add gold paths last, as a separate pass.
7. Split 30% dev / 70% test, stratified by type and hops. Keep the test split locked until final runs.

**Done when:** the dataset validates against the contract, agreement is reported, and the type balance is documented.

### WS-F: Evaluation harness
One command: `evaluate --system X --split dev|test`, writing a `RunRecord` with config, seed and model versions.

| Metric | Method | Applies to |
|---|---|---|
| Answer accuracy | Key-fact precision/recall/F1 | All |
| Numeric accuracy | Exact match on values and units | All |
| Evidence recall | Gold section found in retrieved context | All |
| Path correctness | Overlap with gold path | Graph systems |
| Faithfulness + hallucination rate | Claim-level check by 7-8B judge + NLI | All |
| Abstention | Correct refusal on unanswerable items | All |
| Citation validity | Citations that resolve and support the claim | All |
| Cost | Latency, peak VRAM, tokens | All (answers RQ3) |

**Ablations (these make RQ1 and RQ2 answerable):**

| ID | System | Isolates |
|---|---|---|
| A0 | Dense RAG | Proposal's baseline |
| A1 | BM25 + dense RAG | Stronger baseline |
| A2 | Graph only, no fallback | Graph value alone |
| A3 | Full system, no table metrics | Table-aware parsing |
| A4 | **Full system** | Main result |
| A5 | Full system, fixed pipeline, no routing | Whether "agentic" helps |
| A6 | Full system on hand-corrected KG (subset) | Ceiling: extraction error vs. retrieval error |
| A7 | 1.5B vs. 3B generator | Model size (RQ3) |

**Statistics:** paired bootstrap confidence intervals and McNemar's test between systems.
**Human evaluation:** 50-100 test questions, 2-3 raters, blind to system, on the proposal's four 1-5 scales. Report agreement, and use these ratings to validate the automatic judge.
**Error analysis:** by question type and by failure mode (retrieval, hallucination, numeric, path).

**Done when:** the seed slice run produces a full results table, and judge-human correlation is reported on real data.

### WS-G: Demo UI
Gradio, since its share link works directly from Colab. Show the query box, cited answer, PyVis evidence subgraph, route taken, and links to source sections. Include a "not legal or compliance advice" notice and the corpus snapshot date.

Keep a cached mode that replays stored answers, so a live presentation survives a dropped GPU session.

**Done when:** it runs on canned JSON, then live, and cached mode works with no GPU.

### WS-H: Literature + paper
Rebuild related work with verified references (section 1), and add GraphRAG-style systems such as Microsoft GraphRAG, LightRAG and HippoRAG. Log the novelty search. Draft the intro, related work, dataset and method sections while experiments run. Add a dataset card, a limitations section, and licence notes for redistributing the documents.

**Done when:** every citation is verified, and every number in the paper traces back to a `RunRecord`.

---

## 7. Milestones (integration gates)

| Gate | Meaning | Needs |
|---|---|---|
| **M0 Data flowing** | GitHub live, scrapers collecting, SBP/SECP access settled, seed slice and contracts done, T4 spike recorded | Sections 3-4, WS-0 |
| **M1 Walking skeleton** | A seed query runs through the graph system, baseline, evaluation and UI | WS-B, C, D, F, G on the seed slice |
| **M2 Full corpus** | Full corpus parsed, metrics and first KG built; baseline runs on it | WS-A, first WS-B pass |
| **M3 Dev results** | A0 vs. A4 on dev, plus error analysis and tuning | WS-C, D, F, dev split |
| **M4 Frozen system** | Code, KG and prompts tagged; test split unlocked; all ablations and human evaluation run | All |
| **M5 Release** | Paper, dataset, code and demo published | WS-G, H |

**Decide at M3:** if the graph doesn't beat the baseline on dev, use A2, A3 and A6 to find out why before more tuning. A careful negative result is still publishable, so report it honestly rather than tuning against the test set.

---

## 8. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| SBP or SECP block automated access | High | Respect the block; browser download plus `manual_import`, which is practical at 15-20 documents |
| Site layouts change | Low | Saved HTML tests, verify step, and files are kept once downloaded |
| Small-model extraction is noisy | High | Rules first, constrained decoding, bake-off, gold set, A6 to measure the damage |
| Benchmark takes too long | High | Start early; start with 3-4 question types; 300 is enough for the core claim |
| Table parsing fails on messy layouts | High | Per-family rules; hand-correct the highest-value tables and disclose this |
| Multi-hop synthesis exceeds a 1-3B model | High | Code does the reasoning (paths, validator), the LLM only writes; compare with A7 |
| GPU quota or session loss | Medium | Resumable jobs, external checkpoints, batch runs, Kaggle and Colab both usable |
| Regulations change mid-project | Medium | Fixed snapshot date, stated in the demo and paper |
| Redistribution limits on documents | Medium | Release KG, QA items and URLs if full text can't be shared |
| Contract changes break parallel work | Medium | Agreed changes only, CI on the seed slice catches breakage |
| Agent loops or latency | Medium | One retry, timeouts, A5 shows if routing is worth it |

---

## 9. Verification

- **Continuous:** CI runs unit tests, contract validation, scraper tests on saved HTML, and a full seed slice run on every push.
- **Scrapers:** a live dry-run per source, then confirm every manifest row has a valid PDF, a matching hash and a source URL.
- **GitHub:** rerun `sync_issues.py` and confirm it creates no duplicates; confirm a merged PR closes its issue and moves its card.
- **Per workstream:** each "Done when" above is its acceptance test.
- **End to end at M4:** from a clean checkout on a fresh Colab or Kaggle T4, rebuild from `manifest.csv` through parsing, KG and evaluation with one documented command sequence, and confirm the results match the recorded `RunRecord` within tolerance.
- **Research integrity:** confirm the test split was only run after the M4 tag, QA authors had no KG access, and each paper number links to a run.
- **Demo:** run 10 unseen questions live, plus a cached-mode run with no GPU.

## 10. After approval

1. You install `gh` and log in (section 4).
2. I save this plan as `D:\ds\PROJECT_PLAN.md`, scaffold the repo, create the private GitHub repo, and push it together with the milestones, labels, issues and board.
3. I build the shared scraper client and run the SBP and SECP access tests.
4. I build the FBR, HBL and Meezan adapters and start collecting real documents, each through its own issue and PR.

The literature check (WS-H) and annotation guide (WS-E) need no code, so they can start at the same time.
