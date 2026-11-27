# Data sources

Access was tested on 2026-11-05 from one machine in Pakistan, using the project's real User-Agent.

| Source | Automated access | How documents are collected |
|---|---|---|
| FBR | Allowed. No robots file, and the Terms of Use do not mention automated access | `--source fbr` |
| HBL | Allowed by `robots.txt` | `--source hbl` |
| Meezan Bank | Allowed by `robots.txt` | `--source meezan` |
| SBP | **Refused.** HTTP 403, including on `robots.txt` | [Manual download](manual_download.md) |
| SECP | **Refused.** HTTP 403 on content pages | [Manual download](manual_download.md) |

These refusals are respected: the scrapers never spoof a browser or work around a block.

## Limits on use

- **FBR:** the [Terms of Use](https://www.fbr.gov.pk/Term-of-Use/544) give residents and citizens of Pakistan limited permission to copy material without changes, for sharing information at no cost. Review this before publishing any document text.
- **SECP:** `robots.txt` declares `ai-train=no, use=reference`. SECP text is used for retrieval/reference only, never for model fine-tuning (`securities-a7adf24d6aa7`, `securities-0f6dadf61cf8`, manually downloaded 2026-11-17).
- **SBP:** public regulatory circulars and Prudential Regulations (`state-*`, 14 documents manually downloaded 2026-11-17; URLs in `data/raw/manifest.csv` follow SBP's URL scheme and cannot be auto-verified via `ingest.scrape --verify` due to HTTP 403).
- **Banks:** HBL and Meezan schedules are public documents on their websites; keep raw PDFs private.

Raw PDFs stay out of git. Only `data/raw/manifest.csv` is committed.

## Known issues

- **Meezan dead links:** the Jul-Dec 2026, Jan-Jun 2025 and Jul-Dec 2025 schedule links redirect to the homepage, so verification rejects them.
- **Finance Act 2025:** almost no text layer in the first 15 pages, so it needs OCR.
- **HBL:** the pool includes addenda and internal-reference (`P-INST`) copies, which should be narrowed during curation.
