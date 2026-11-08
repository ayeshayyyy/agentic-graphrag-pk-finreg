"""Command line entry point.

    python -m ingest.scrape --source fbr --dry-run
    python -m ingest.scrape --source all
    python -m ingest.scrape --manual-import
    python -m ingest.scrape --verify
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from ingest.collector import Manifest, collect, verify_pdf
from ingest.scrapers.base import PoliteClient
from ingest.scrapers.manual_import import import_inbox
from ingest.scrapers.sources import ADAPTERS, BLOCKED_SOURCES


def verify_all(manifest: Manifest, raw_dir: Path) -> int:
    """Re-check every manifest row against the file on disk. Returns the problem count."""
    problems = 0
    for row in manifest.rows:
        path = raw_dir / row.path
        try:
            data = path.read_bytes()
            verify_pdf(data)
            if hashlib.sha256(data).hexdigest() != row.sha256:
                raise ValueError("hash does not match the manifest")
            if not row.source_url:
                raise ValueError("no source URL")
        except (OSError, ValueError) as error:
            problems += 1
            print(f"  BAD {row.doc_id}: {error}")
    print(f"verified {len(manifest.rows) - problems}/{len(manifest.rows)} documents")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [*ADAPTERS, *BLOCKED_SOURCES, "all"]
    parser.add_argument("--source", choices=choices)
    parser.add_argument("--dry-run", action="store_true", help="list without downloading")
    parser.add_argument("--limit", type=int, help="stop after this many candidates per source")
    parser.add_argument("--manual-import", action="store_true", help="import from data/inbox")
    parser.add_argument("--verify", action="store_true", help="re-check the whole manifest")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    raw_dir = args.data_dir / "raw"
    manifest = Manifest(raw_dir / "manifest.csv")

    if args.verify:
        return 1 if verify_all(manifest, raw_dir) else 0
    if args.manual_import:
        added, problems = import_inbox(args.data_dir / "inbox", manifest, raw_dir)
        print(f"imported {added}, problems {problems}")
        return 1 if problems else 0
    if not args.source:
        parser.error("choose --source, --manual-import or --verify")

    if args.source in BLOCKED_SOURCES:
        print(f"{args.source}: {BLOCKED_SOURCES[args.source]}")
        print("Download the PDFs in a browser and use --manual-import.")
        return 2

    client = PoliteClient()
    names = list(ADAPTERS) if args.source == "all" else [args.source]
    exit_code = 0
    for name in names:
        print(f"[{name}]")
        report = collect(ADAPTERS[name](), client, manifest, raw_dir, args.dry_run, args.limit)
        print(
            f"  found {report.found}, added {len(report.added)}, "
            f"skipped {report.skipped}, failed {len(report.failed)}"
        )
        if report.blocked or report.failed:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
