# Curated corpus (issue #13)

Target: 15-20 core documents chosen around the proposal's three example questions, including the amending
documents. **Status: all four sources are in — FBR (5), HBL (20, including 2025/2026 schedules and addenda),
Meezan Bank (1), SBP (14, #7) and SECP (2, #8); SBP/SECP added 2026-11-17 by manual download. Total: 42 documents
in `data/raw/manifest.csv` and `data/processed/documents.csv`.**

> **Note on 15–20 vs. 28 vs. 42 counts:** The proposal targeted 15–20 core documents; the table below lists 28 logical
> entries (grouping HBL's 2026 addenda under 11–12 and excluding the 2025 HBL schedules/addenda that are kept in the
> corpus as `superseded` for period comparisons), which together equal all **42** files tracked in `data/raw/manifest.csv`.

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
| 13 | state-1e807b3d0b09 | SBP Prudential Regulations for SME Financing (updated 16.07.2026) | regulator side of SME lending: limits, rescheduling, provisioning (#7) |
| 14 | state-bde77d286503 | SBP Prudential Regulations for Consumer Financing (updated 03.08.2016) | consumer loans, credit cards, auto finance limits |
| 15 | state-53189f5369cc | SBP Prudential Regulations for Corporate / Commercial Banking (updated June 2024) | exposure limits, R-8 classification and rescheduling, dividends (R-10) |
| 16 | state-5204fda56d00 | BPRD Circular No. 13 of 2016 (R-8 rescheduling / restructuring) | amending circular: AMENDS edge into the Corporate PRs |
| 17 | state-aba058b0bbc2 | BSD Circular No. 10 of 2009 (provisioning, FSV benefit) | amending circular across the three PR booklets |
| 18 | state-83a4f2eabff7 | BPRD Circular Letter No. 32 of 2009 (consumer R-13) | amending circular: consumer auto finance |
| 19 | state-6cae020831aa | BPRD Circular Letter No. 4 of 2000 (rescheduling of NPLs) | historical rescheduling rules: temporal questions |
| 20 | state-b337d409fe94 | FE Circular No. 03 of 2026 (Non-Resident Shareholding Registration System) | dividend repatriation to foreign shareholders |
| 21-22 | state-a8f13401b3cb, state-1ab3874b3665 | BPRD C15/2009 (visually impaired customers), BSD CL8/2009 (foreign bank auditors) | off-topic distractors for retrieval and abstention |

The SBP circulars are web pages saved as PDF (one tall image page each) and are read by OCR. Their
`source_url`s in `data/raw/manifest.csv` follow SBP's URL scheme and still need confirming from the
browser history (licence_note says "confirm"). The same holds for the SECP URLs and for the
BC&FRF version date, which comes from the PDF's creation date.
| 23 | state-93f17102d6a7 | SBP Prudential Regulations for SME Financing (issued 06.11.2025) | previous SME edition: SUPERSEDES edge, period comparison |
| 24 | state-2eccb4b75e27 | SBP AML/CFT/CPF Regulations (updated to 28.11.2022) | customer due diligence, account-opening documents (REQUIRES_DOC) |
| 25 | state-bfd5b3378def | BPRD Circular Letter No. 33 of 2022 | cover circular amending the AML regulations (dormant accounts) |
| 26 | state-833c41567790 | SBP Business Conduct & Fair Treatment of Consumers framework (BPRD C4/2025) | consumer-side rules behind the bank schedules: account TAT, cards, disclosures |
| 27 | securities-a7adf24d6aa7 | SECP Companies (Distribution of Dividends) Regulations 2017 (amended to 24.11.2020) | company side of dividend payment, links to SBP FE Circular 3/2026 (#8) |
| 28 | securities-0f6dadf61cf8 | SECP Companies Regulations 2024 (updated to 25.07.2025) | company compliance for private companies (#8) |

SECP text is used for retrieval only, never for training (`ai-train=no`).

The 2025 HBL schedules stay in the corpus (they are parsed and in the KG as `superseded`) but are not the
focus of new QA items, except for period comparisons.

Done when: the list is final with reasons, `python -m ingest.scrape --verify` passes, and the Kaggle dataset
holds exactly these files.
