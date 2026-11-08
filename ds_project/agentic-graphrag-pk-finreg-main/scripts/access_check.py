"""One honest request per source, reporting what each site allows.

Sends the project's real User-Agent through PoliteClient. A host that refuses is not
contacted again in the same run.

Usage: python scripts/access_check.py [--save DIR]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from ingest.scrapers.base import AccessBlocked, PoliteClient

TARGETS = {
    "sbp-circulars": "https://www.sbp.org.pk/circulars/",
    "sbp-prudential": "https://www.sbp.org.pk/publications/prudential/index.htm",
    "secp-laws": "https://www.secp.gov.pk/laws/",
    "fbr-acts": "https://www.fbr.gov.pk/act-rules-ordinances/131226",
    "fbr-ito": "https://www.fbr.gov.pk/Categ/Income-Tax-Ordinance/326",
    "fbr-terms": "https://www.fbr.gov.pk/Term-of-Use/544",
    "hbl-sobc": "https://www.hbl.com/resources/schedule-of-bank-charges",
    "meezan-home": "https://www.meezanbank.com/",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path, help="directory to keep fetched HTML in")
    args = parser.parse_args()
    client = PoliteClient()
    blocked_hosts: set[str] = set()
    for name, url in TARGETS.items():
        host = url.split("/")[2]
        if host in blocked_hosts:
            print(f"{name:16} SKIPPED  host already refused")
            continue
        try:
            html = client.get_html(url)
        except AccessBlocked as refusal:
            blocked_hosts.add(host)
            print(f"{name:16} BLOCKED  {refusal}")
            continue
        except Exception as error:  # noqa: BLE001 - this is a diagnostic report
            print(f"{name:16} ERROR    {type(error).__name__}: {error}")
            continue
        pdfs = len(re.findall(r"\.pdf", html, flags=re.IGNORECASE))
        print(f"{name:16} OK       {len(html)} chars, {pdfs} .pdf mentions")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            (args.save / f"{name}.html").write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
