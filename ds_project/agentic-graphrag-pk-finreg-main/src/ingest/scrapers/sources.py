"""Adapters for the sites that allow automated access, plus the list of those that do not.

Page structures were read from the live sites on 2026-11-05. Saved link markup from those
pages lives in tests/fixtures, so a layout change shows up as a clear test or dry-run gap.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from contracts import Candidate
from ingest.scrapers.base import Adapter, PoliteClient

MIN_YEAR = 2025
FBR_TERMS_NOTE = (
    "FBR Terms of Use (fbr.gov.pk/Term-of-Use/544): limited permission to copy for sharing "
    "information without cost; do not redistribute modified copies. Keep raw file private."
)
BANK_NOTE = "Published by the bank on its public website. Keep raw file private."

# Refused automated access on 2026-11-05, so these use manual import instead.
BLOCKED_SOURCES = {
    "sbp": "sbp.org.pk returns HTTP 403 to automated clients, including for robots.txt.",
    "secp": "secp.gov.pk returns HTTP 403 on content pages; robots.txt sets ai-train=no.",
}


def clean_text(value: str) -> str:
    return " ".join(value.split())


def pdf_links(html: str, base_url: str) -> Iterator[tuple[str, str]]:
    """Yield (title, absolute_url) for each document link, without repeats."""
    seen: set[str] = set()
    for anchor in BeautifulSoup(html, "lxml").find_all("a", href=True):
        href = anchor["href"].strip()
        if not re.search(r"\.pdf($|\?)|/Downloads/\?id=", href, flags=re.IGNORECASE):
            continue
        url = urljoin(base_url, href)
        if url not in seen:
            seen.add(url)
            yield clean_text(anchor.get_text(" ")), url


def amended_date(title: str) -> str:
    """Return the date in 'Amended upto 30.06.2026' as ISO, or '' if it isn't numeric."""
    match = re.search(r"(\d{2})[.-](\d{2})[.-](\d{4})", title)
    return f"{match[3]}-{match[2]}-{match[1]}" if match else ""


class FbrAdapter(Adapter):
    name = "fbr"
    licence_note = FBR_TERMS_NOTE
    base = "https://www.fbr.gov.pk"
    ordinance_page = f"{base}/Categ/Income-Tax-Ordinance/326"
    rules_page = f"{base}/categ/income-tax-rules-2002/335"
    finance_page = f"{base}/Categ/Finance-Acts/620"

    def __init__(self, min_year: int = MIN_YEAR - 1) -> None:
        self.min_year = min_year

    def _candidate(self, title: str, url: str, listing: str, doc_type: str) -> Candidate:
        return Candidate(
            regulator="FBR",
            publisher="Federal Board of Revenue",
            title=title,
            source_url=url,
            listing_url=listing,
            doc_type=doc_type,
            version_date=amended_date(title),
        )

    def _latest_consolidated(self, html: str, listing: str, name: str, doc_type: str):
        """FBR lists newest first, so the first matching link is the current text."""
        for title, url in pdf_links(html, listing):
            if name.lower() in title.lower() and re.search(r"amended|updated", title, re.IGNORECASE):
                return self._candidate(title, url, listing, doc_type)
        return None

    def parse_ordinance(self, html: str) -> Iterator[Candidate]:
        found = self._latest_consolidated(
            html, self.ordinance_page, "Income Tax Ordinance, 2001", "ordinance"
        )
        if found:
            yield found

    def parse_rules(self, html: str) -> Iterator[Candidate]:
        found = self._latest_consolidated(
            html, self.rules_page, "Income Tax Rules, 2002", "rules"
        )
        if found:
            yield found

    def parse_finance_acts(self, html: str) -> Iterator[Candidate]:
        for title, url in pdf_links(html, self.finance_page):
            year = re.search(r"\b(20\d{2})\b", title)
            if title.lower().find("finance") >= 0 and year and int(year[1]) >= self.min_year:
                yield self._candidate(title, url, self.finance_page, "amending-act")

    def discover(self, client: PoliteClient) -> Iterator[Candidate]:
        yield from self.parse_ordinance(client.get_html(self.ordinance_page))
        yield from self.parse_rules(client.get_html(self.rules_page))
        yield from self.parse_finance_acts(client.get_html(self.finance_page))


def half_year(text: str) -> str:
    """Map 'July to December 2026' or 'Jan-Jun 2026' to '2026-H2' or '2026-H1'."""
    year = re.search(r"20\d{2}", text)
    if not year:
        return ""
    if re.search(r"jul", text, re.IGNORECASE):
        return f"{year[0]}-H2"
    return f"{year[0]}-H1" if re.search(r"jan", text, re.IGNORECASE) else year[0]


class HblAdapter(Adapter):
    name = "hbl"
    licence_note = BANK_NOTE
    listing = "https://www.hbl.com/resources/schedule-of-bank-charges"

    def __init__(self, min_year: int = MIN_YEAR) -> None:
        self.min_year = min_year

    def parse(self, html: str) -> Iterator[Candidate]:
        for title, url in pdf_links(html, self.listing):
            is_schedule = re.search(r"SOBC|Schedule.of.Bank.Charges", url, re.IGNORECASE)
            if not is_schedule or re.search(r"urdu", f"{title} {url}", re.IGNORECASE):
                continue
            version = half_year(title or url)
            if version and int(version[:4]) >= self.min_year:
                yield Candidate(
                    regulator="BANK",
                    publisher="HBL",
                    title=title,
                    source_url=url,
                    listing_url=self.listing,
                    doc_type="schedule-of-charges",
                    version_date=version,
                )

    def discover(self, client: PoliteClient) -> Iterator[Candidate]:
        yield from self.parse(client.get_html(self.listing))


class MeezanAdapter(Adapter):
    name = "meezan"
    licence_note = BANK_NOTE
    listing = "https://www.meezanbank.com/"
    pattern = re.compile(r"SOC-ENG-(Jan-Jun|Jul-Dec)-(20\d{2})\.pdf$", re.IGNORECASE)

    def __init__(self, min_year: int = MIN_YEAR) -> None:
        self.min_year = min_year

    def parse(self, html: str) -> Iterator[Candidate]:
        for title, url in pdf_links(html, self.listing):
            match = self.pattern.search(url)
            if match and int(match[2]) >= self.min_year:
                period = f"{match[1]} {match[2]}"
                yield Candidate(
                    regulator="BANK",
                    publisher="Meezan Bank",
                    title=f"Schedule of Charges {period}",
                    source_url=url,
                    listing_url=self.listing,
                    doc_type="schedule-of-charges",
                    version_date=half_year(period),
                )

    def discover(self, client: PoliteClient) -> Iterator[Candidate]:
        yield from self.parse(client.get_html(self.listing))


ADAPTERS: dict[str, type[Adapter]] = {
    "fbr": FbrAdapter,
    "hbl": HblAdapter,
    "meezan": MeezanAdapter,
}
