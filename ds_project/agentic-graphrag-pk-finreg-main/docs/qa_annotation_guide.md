# QA annotation guide (issue #36)

How to write the benchmark questions (#37, #38) and review them (#39). Resolves #62 (benchmark
circularity): **authors work from the source PDFs only and never look at the KG, the chunks, or system
output.**

## What to write

300-500 questions over the corpus in `docs/corpus.md`, about 10% unanswerable. Aim for this mix:

| type | share | example |
|---|---|---|
| `fee_lookup` | 20% | What does HBL charge for an L/C amendment (Jul-Dec 2026)? |
| `provision_lookup` | 15% | At what rate is tax deducted from salary under section 149? |
| `definition` | 5% | How does the Ordinance define "non-resident person"? |
| `exception` | 10% | Which accounts are exempt from cheque book charges? |
| `amendment` | 15% | What did the Finance Act 2025 change in section 149? |
| `temporal_comparison` | 10% | Did the fee change between Jan-Jun and Jul-Dec 2026? |
| `cross_document` | 10% | Is the IBFT charge the same at HBL and Meezan? |
| `required_documents` | 5% | Which documents are needed to ...? |
| `unanswerable_out_of_corpus` / `unanswerable_not_stated` | 10% | asks for something the corpus doesn't contain |

`hops`: how many separate facts or documents you had to combine (1 = one passage; 2 = two passages or a
document plus its amendment; 3+ = more).

## Rules for a good item

1. The answer must be stated in the documents. Don't use outside knowledge.
2. Name the period or document version when it matters ("July to December 2026 schedule", "Finance Act 2025").
3. **key_facts**: the minimum facts a correct answer must contain, copied exactly
   (`Rs. 1,400`, `average rate of tax`, `section 81`). These are what the automatic scorer checks.
4. **quote**: copy the exact supporting text from the PDF (one sentence or table cell is enough) with its
   `doc_id` and printed PDF page number. Several spans are separated by ` || `.
5. Unanswerable items: plausible questions the corpus can't answer. Leave key_facts and quote empty.
6. Don't copy the document's wording into the question. Paraphrase it, as a customer or a compliance
   officer would ask.

## Workflow

1. Copy the sheet template (columns in `scripts/qa_tools.py`) and give each author an id prefix (`ay-001`, `at-001`, ...).
2. Pilot (#37): 30 items, then a second person reviews all 30. Compute agreement with
   `python scripts/qa_tools.py kappa review_a.csv review_b.csv`. Revise this guide if kappa < 0.6.
3. Scale (#38) to 300-500. Convert with `python scripts/qa_tools.py from-csv sheet.csv data/qa/all.jsonl`, then run
   `check` so every quote is verified against the source text.
4. Second review (#39) of every item: accept/reject and the reviewer's own type label. Report Cohen's kappa.
5. Gold paths (#40) are added afterwards, in a separate pass, by someone who did not author the item.
6. Split (#40): `python scripts/qa_tools.py split data/qa/all.jsonl` (30/70 dev/test, stratified by type, hops
   and answerability). Commit `data/qa/test.sha256`. **Nobody looks at test results until M4.**
