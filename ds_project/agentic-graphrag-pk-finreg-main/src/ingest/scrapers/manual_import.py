"""Add PDFs a person downloaded in a browser, for sites that refuse automated access.

Put each PDF in data/inbox/ and list it in data/inbox/inbox.csv with these columns:
    filename,regulator,publisher,title,source_url,listing_url,doc_type,version_date,licence_note

Files keep the same provenance as scraped ones, marked acquired_via=manual.
"""

from __future__ import annotations

import csv
from pathlib import Path

from contracts import Candidate
from ingest.collector import Manifest, VerificationError, store_document


def import_inbox(inbox: Path, manifest: Manifest, raw_dir: Path, log=print) -> tuple[int, int]:
    """Import everything listed in inbox.csv. Returns (added, problems)."""
    listing = inbox / "inbox.csv"
    if not listing.exists():
        raise FileNotFoundError(f"{listing} not found; see this module's docstring")
    added = problems = 0
    with listing.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            pdf = inbox / row["filename"]
            if not row.get("source_url"):
                log(f"  SKIPPED {row['filename']}: source_url is required for provenance")
                problems += 1
                continue
            if not pdf.exists():
                log(f"  MISSING {pdf}")
                problems += 1
                continue
            candidate = Candidate(
                regulator=row["regulator"],
                publisher=row["publisher"],
                title=row["title"],
                source_url=row["source_url"],
                listing_url=row.get("listing_url", ""),
                doc_type=row["doc_type"],
                version_date=row.get("version_date", ""),
            )
            try:
                doc = store_document(
                    pdf.read_bytes(),
                    candidate,
                    manifest,
                    raw_dir,
                    "manual",
                    row.get("licence_note", ""),
                )
            except VerificationError as error:
                log(f"  REJECTED {pdf.name}: {error}")
                problems += 1
                continue
            if doc is None:
                log(f"  duplicate content: {pdf.name}")
            else:
                added += 1
                log(f"  added {doc.doc_id}: {doc.title}")
    return added, problems
