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

**SBP**
- [ ] Prudential Regulations for SME Financing
- [ ] Prudential Regulations for Consumer Financing
- [ ] Prudential Regulations for Corporate/Commercial Banking
- [ ] Circulars that amend the above, especially on rescheduling and restructuring of loans
- [ ] Any circular on foreign exchange rules for dividend remittance to foreign shareholders

**SECP**
- [ ] Companies Act 2017, sections on dividends and related compliance
- [ ] Compliance circulars and guidelines for private companies

Use the current version of each document, and note its date. These titles come from the proposal and may differ on the regulators' sites.
