# Curated corpus (issue #13) — draft

Target: 15-20 documents chosen around the proposal's three example questions, including the amending
documents. **Status: FBR and bank parts are in; SBP (#7) and SECP (#8) slots wait for the manual downloads.**

| # | doc_id | Document | Why it is in |
|---|---|---|---|
| 1 | federal-1b611d31c667 | Income Tax Ordinance 2001 (amended to 30.06.2026) | the statute most tax questions resolve to; footnotes give amendment history |
| 2 | federal-6748584fa32d | Income Tax Rules 2002 (amended to 15.09.2026) | procedures, forms and certificates the Ordinance refers to |
| 3 | federal-6b12faf0b1e9 | Finance Act 2024 | amending act: AMENDS edges into the Ordinance |
| 4 | federal-a17a0c7d2082 | Finance Act 2025 | amending act |
| 5 | federal-49ad283594c4 | Finance Act 2026 | amending act, current year |
| 6 | hbl-614f617c3c2f | HBL SOBC Jul-Dec 2026 | current conventional schedule |
| 7 | hbl-5109930f9e0b | HBL SOBC Jan-Jun 2026 | previous period: temporal comparisons, SUPERSEDES |
| 8 | hbl-7703e8b6bf8d | HBL ISOBC Jul-Dec 2026 | Islamic schedule: conventional vs Islamic questions |
| 9 | hbl-6dc243441d8d | HBL ISOBC Jan-Jun 2026 | previous Islamic period |
| 10 | meezan-49f6a83ddc2d | Meezan Bank schedule Jan-Jun 2026 | second bank: cross-bank questions |
| 11-12 | (addenda) | HBL addenda for 2026 periods | small amendments to schedules |
| 13-15 | SBP | Prudential Regulations (consumer / SME), the circular(s) amending them, AML/CFT regulations on account opening | regulator side of the bank questions (#7) |
| 16-18 | SECP | regulations on [to choose with #8] and their amendments | cross-regulatory questions (#8); no training on SECP text (`ai-train=no`) |

The 2025 HBL schedules stay in the corpus (they are parsed and in the KG as `superseded`) but are not the
focus of new QA items, except for period comparisons.

Done when: the list is final with reasons, `python -m ingest.scrape --verify` passes, and the Kaggle dataset
holds exactly these files.
