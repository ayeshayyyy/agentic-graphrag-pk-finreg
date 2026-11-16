# Parse accuracy (Stage 3 "done when", issues #15-#17)

Measured 2026-11-16 on the final parse (`scripts/check_parse.py`). Goes into the paper (section 3).

## Section labels: 10 random pages per document family

A page counts as correct when every label assigned to its text matches the heading context visible on the
page (deepest level: section / sub-section for statutes, item / sub-item for bank schedules).

| Family | Documents sampled | Correct | Errors |
|---|---|---:|---|
| Income Tax Ordinance | federal-1b611d31c667 | 10/10 | — |
| Income Tax Rules | federal-6748584fa32d | 10/10 at section level | 1 container error: Part VIII(A) of the First Schedule (p443) labelled under chapter XIX |
| Finance Acts (OCR) | 2024, 2025, 2026 | 10/10 | — (Finance Act 2025 s.4 is merged into s.3: its number sits alone above an amount line) |
| Bank schedules | HBL SOBC, HBL ISOBC, Meezan | 9/10 | HBL ISOBC p22: item labels right, "Part" level missing |
| **All** | | **39/40 (97.5%)** | |

Errors found and fixed on the way (first pass 33/40): quoted inserted sections (`"7E.`), Rules' `CHAPTER - II`
running headers, numbered tariff lines in Finance Act schedules taken as sections, upper-case sub-headings
taken as top-level bank sections, Meezan letter headings above tables and number rows taken as items.

## Table values

`reports/metric_exactness.json`: **11,182 / 11,182 MetricTuple values (100%) occur verbatim on their PDF page**
(whitespace-insensitive). Values are copied from the cells, so this checks that no value was invented, merged or
split across cells. It does not check that a value is attached to the right row/column header; that is covered
by the label check above and by the seed QA items, whose answers were read from the PDFs.

## Chunks

`reports/parse_report.json`: 4,703 parents (max 800 tokens) and 6,460 children (max 450 bge-small tokens;
0 over the limit); every chunk validates against `contracts.models.Chunk`. This closes #55 (embedder truncation).
