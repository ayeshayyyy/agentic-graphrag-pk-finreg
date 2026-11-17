# Manual download: SBP and SECP

These sites refuse automated access, so a person downloads these public documents in a normal browser.

## Steps

1. Download each PDF into `data/inbox/`.
2. Add a row for it to `data/inbox/inbox.csv`. The `source_url` column is required.
3. Run `python -m ingest.scrape --manual-import`.
4. Run `python -m ingest.scrape --verify`.

`inbox.csv` format:

```csv
filename,regulator,publisher,title,source_url,listing_url,doc_type,version_date,licence_note
pr-sme.pdf,SBP,State Bank of Pakistan,Prudential Regulations for SME Financing,<page URL>,,regulation,<YYYY-MM-DD>,
```

## Checklist

**SBP** (done 2026-11-17)
- [x] Prudential Regulations for SME Financing (July 2026, plus the November 2025 edition)
- [x] Prudential Regulations for Consumer Financing (2016 booklet; replace if SBP publishes a newer one)
- [x] Prudential Regulations for Corporate/Commercial Banking (June 2024)
- [x] Circulars that amend the above: BPRD C13/2016, BSD C10/2009, BPRD CL32/2009, BPRD CL4/2000
- [x] Dividend remittance to foreign shareholders: FE Circular 3/2026
- [x] AML/CFT/CPF Regulations (2022) with BPRD CL33/2022; Business Conduct & FTC framework (BPRD C4/2025)

**SECP** (done 2026-11-17)
- [x] Companies (Distribution of Dividends) Regulations 2017, amended to 2020 (instead of the whole Companies Act)
- [x] Companies Regulations 2024, updated to 25.07.2025

**Still to do:** confirm each `source_url` in `data/raw/manifest.csv` (they were filled from the regulators' URL
patterns, not copied from the browser).

Use the current version of each document, and note its date. These titles come from the proposal and may differ on the regulators' sites.
