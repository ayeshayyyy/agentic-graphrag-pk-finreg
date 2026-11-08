"""Download, verify and record documents. Shared by scraping and manual import."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from contracts import Candidate, SourceDoc
from ingest.scrapers.base import AccessBlocked, Adapter, PoliteClient

MIN_PDF_BYTES = 2048
FIELDS = list(SourceDoc.model_fields)


class VerificationError(ValueError):
    """The bytes are not a usable PDF, for example an HTML error page."""


def verify_pdf(data: bytes) -> str:
    """Check the bytes are a real PDF and return their SHA-256."""
    if len(data) < MIN_PDF_BYTES:
        raise VerificationError(f"only {len(data)} bytes")
    if b"%PDF-" not in data[:1024]:
        raise VerificationError("no %PDF header, likely an HTML page or soft 404")
    if b"%%EOF" not in data[-2048:]:
        raise VerificationError("no %%EOF trailer, likely a truncated download")
    return hashlib.sha256(data).hexdigest()


class Manifest:
    """data/raw/manifest.csv: the record of what was collected and from where."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[SourceDoc] = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as handle:
                self.rows = [SourceDoc(**row) for row in csv.DictReader(handle)]

    def has_url(self, url: str) -> bool:
        return any(row.source_url == url for row in self.rows)

    def has_hash(self, sha256: str) -> bool:
        return any(row.sha256 == sha256 for row in self.rows)

    def add(self, doc: SourceDoc) -> None:
        self.rows.append(doc)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(row.model_dump() for row in self.rows)


def store_document(
    data: bytes,
    candidate: Candidate,
    manifest: Manifest,
    raw_dir: Path,
    acquired_via: str,
    licence_note: str,
) -> SourceDoc | None:
    """Verify bytes, save them and add a manifest row. Returns None for a duplicate."""
    sha256 = verify_pdf(data)
    if manifest.has_hash(sha256):
        return None
    doc_id = f"{candidate.publisher.split()[0].lower()}-{sha256[:12]}"
    target = raw_dir / candidate.regulator.lower() / f"{doc_id}.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    doc = SourceDoc(
        **candidate.model_dump(),
        doc_id=doc_id,
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sha256=sha256,
        acquired_via=acquired_via,
        licence_note=licence_note,
        path=target.relative_to(raw_dir).as_posix(),
    )
    manifest.add(doc)
    return doc


@dataclass
class RunReport:
    found: int = 0
    added: list[str] = field(default_factory=list)
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    blocked: str = ""


def collect(
    adapter: Adapter,
    client: PoliteClient,
    manifest: Manifest,
    raw_dir: Path,
    dry_run: bool = False,
    limit: int | None = None,
    log=print,
) -> RunReport:
    """Run one adapter. Any refusal ends the run; a bad single file does not."""
    report = RunReport()
    try:
        for candidate in adapter.discover(client):
            report.found += 1
            if limit is not None and report.found > limit:
                report.found -= 1
                break
            if manifest.has_url(candidate.source_url):
                report.skipped += 1
                continue
            if dry_run:
                log(f"  would fetch: {candidate.title} <{candidate.source_url}>")
                continue
            try:
                data = client.download(candidate.source_url)
                doc = store_document(
                    data, candidate, manifest, raw_dir, "scraped", adapter.licence_note
                )
            except AccessBlocked:
                raise
            except Exception as error:  # noqa: BLE001 - report and carry on to the next file
                report.failed.append(f"{candidate.source_url}: {error}")
                log(f"  FAILED: {candidate.title}: {error}")
                continue
            if doc is None:
                report.skipped += 1
                log(f"  duplicate content: {candidate.title}")
            else:
                report.added.append(doc.doc_id)
                log(f"  added {doc.doc_id}: {candidate.title} ({len(data):,} bytes)")
    except AccessBlocked as refusal:
        report.blocked = str(refusal)
        log(f"  STOPPED, access refused: {refusal}")
    return report
