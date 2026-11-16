"""Bank schedule-of-charges parsing (issues #15 and #16).

Reads the tables straight from the PDF with pdfplumber, walks the rows with a small state
machine that tracks the heading hierarchy (section > part > item > sub-item > sub-sub-item)
across rows *and pages*, and emits:

* one ``bank_row`` Unit per priced row, whose text repeats the full heading path and the
  column headers next to every value (so a child chunk never loses its header), and
* one ``MetricTuple`` per value cell, with the value copied verbatim from the PDF cell.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from contracts.models import MetricTuple

from .structure import Unit

ROMAN = re.compile(r"^\(?(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv)\)?$")
LETTER = re.compile(r"^\(?([a-z])\)?$")
NUMBER = re.compile(r"^(\d{1,2})\.?$")
PART = re.compile(r"^Part\s+[A-Z]$", re.IGNORECASE)
SECTION_LETTER = re.compile(r"^[A-Z]$")
VALUE_HINT = re.compile(
    r"\d|\b(free|nil|waived|n/?a|actual|at cost|not applicable|yes|no)\b|%|rs\.?|pkr|us\s?\$|usd",
    re.IGNORECASE,
)
AMOUNT = re.compile(r"\d[\d,]{2,}|\d+(\.\d+)?\s*%|rs\.?\s*\d|us\s?\$\s*\d|^\d{1,2}$|^-$", re.IGNORECASE)
SHORT_VALUE = re.compile(r"^(free|nil|waived|n/?a|yes|no|actual|at actual|not applicable)\b", re.IGNORECASE)


def looks_like_value(cell: str) -> bool:
    return bool(AMOUNT.search(cell)) or (len(cell) < 25 and bool(SHORT_VALUE.match(cell)))


UNIT_RE = [
    (re.compile(r"%"), "%"),
    (re.compile(r"\bUS\s?\$|\bUSD\b", re.IGNORECASE), "USD"),
    (re.compile(r"\bRs\.?|\bPKR\b|\bRupees\b", re.IGNORECASE), "PKR"),
]
LETTER_HEADING = re.compile(r"^([A-Z])\s*(?:\(([ivx]+)\))?\s*[-–]\s*([A-Z].{2,80})$")
ROMAN_HEADING = re.compile(r"^\((?:[ivx]+)\)\s+[A-Z].{3,80}$")
TOP_BANNER = re.compile(r"\bBANKING\b|\bSCHEDULE OF\b|\bCHANNELS\b|\bPRESTIGE\b|\bPREMIUM\b|\bPREFERRED\b")
FLAG_COL = re.compile(r"\bFED\b|^ST$|/\s?ST\b|\bApplicable\b", re.IGNORECASE)


def norm(cell) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"\(cid:\d+\)", " ", str(cell))).strip()


def unit_of(value: str) -> str:
    for rx, u in UNIT_RE:
        if rx.search(value):
            return u
    return ""


@dataclass
class BankState:
    levels: dict[int, str] = field(default_factory=dict)  # 0 section,1 part,2 item,3 sub,4 subsub
    header: list[str] = field(default_factory=list)
    subheader: list[str] | None = None

    def set(self, level: int, label: str) -> None:
        self.levels = {k: v for k, v in self.levels.items() if k < level}
        self.levels[level] = label
        self.subheader = None

    def path(self) -> list[str]:
        return [self.levels[k] for k in sorted(self.levels)]


def _split_row(cells: list[str]) -> tuple[list[tuple[int, str]], str, int, list[tuple[int, str]]]:
    """Return (markers, description, desc_col, values) for one table row."""
    markers: list[tuple[int, str]] = []
    desc, desc_col = "", -1
    values: list[tuple[int, str]] = []
    for j, c in enumerate(cells):
        if not c:
            continue
        if desc_col < 0 and j <= 2 and (
            NUMBER.match(c) or LETTER.match(c) or ROMAN.match(c) or PART.match(c) or SECTION_LETTER.match(c)
        ):
            markers.append((j, c))
        elif desc_col < 0:
            desc, desc_col = c, j
        else:
            values.append((j, c))
    if markers and desc and not re.search(r"[A-Za-z]{2}", desc):
        # "50 | 25,000 | ..." is a row of numbers (Meezan card limits), not item 50
        values = sorted([*markers, (desc_col, desc), *values])
        markers, desc, desc_col = [], "", -1
    return markers, desc, desc_col, values


def _marker_level(m: str) -> int:
    if PART.match(m) or SECTION_LETTER.match(m):
        return 1
    if NUMBER.match(m):
        return 2
    if ROMAN.match(m):  # check before LETTER: "i", "v", "x" are both; treat as roman
        return 4
    return 3


class BankTableParser:
    def __init__(self, doc_id: str, publisher: str, period: str):
        self.doc_id = doc_id
        self.publisher = publisher
        self.period = period
        self.state = BankState()
        self.units: list[Unit] = []
        self.metrics: list[MetricTuple] = []
        self._last_row: Unit | None = None
        self._last_level3: str | None = None
        self.in_toc = False
        self._prev_sub = False

    def _col_name(self, j: int) -> str:
        hdr = self.state.subheader or self.state.header
        name = hdr[j] if j < len(hdr) and hdr[j] else ""
        if not name:  # merged header cell: borrow the nearest named column to the left
            for k in range(min(j, len(hdr) - 1), -1, -1):
                if hdr[k]:
                    name = hdr[k]
                    break
        return name or f"col{j}"

    def feed_table(self, page: int, t_idx: int, rows: list[list]) -> None:
        table_id = f"{self.doc_id}-p{page:03d}-t{t_idx}"
        for raw in rows:
            cells = [norm(c) for c in raw]
            if not any(cells):
                continue
            first = next(c for c in cells if c)
            if any("page no" in c.lower() for c in cells):  # table of contents starts
                self.in_toc = True
                continue
            if first.lower() == "description" or (first.lower().startswith("description") and len(first) < 30):
                self.in_toc = False
                self.state.header = cells
                self.state.subheader = None
                self._prev_sub = False
                continue
            if self.in_toc:
                continue
            if all(c.upper() in {"", "YES", "NO", "-", "N/A"} for c in cells):
                continue
            markers, desc, desc_col, values = _split_row(cells)
            # a marker alone with no description acts as a level marker for the next rows
            for _, m in markers:
                lvl = _marker_level(m)
                if lvl == 4 and self._last_level3 is None and LETTER.match(m):
                    lvl = 3
                if lvl == 3:
                    self._last_level3 = m
                elif lvl < 3:
                    self._last_level3 = None
            if not values:
                if not desc:
                    continue
                if markers:
                    lvl = _marker_level(markers[-1][1])
                    label = f"{markers[-1][1]} {desc}"
                    if PART.match(markers[-1][1]):
                        label = f"{markers[-1][1]}: {desc}"
                    self.state.set(lvl, label)
                elif desc.isupper() and 7 < len(desc) < 90:
                    # top-level banners ("DOMESTIC BANKING") vs. upper-case sub-headings ("SIGHT BILLS")
                    if 0 not in self.state.levels or TOP_BANNER.search(desc):
                        self.state.set(0, desc)
                    else:
                        self.state.set(3, desc.title())
                elif desc.lower().startswith("note") and self._last_row is not None:
                    self._note(page, desc)
                elif len(desc) < 120 and desc.endswith(":"):
                    self.state.set(3 if 3 not in self.state.levels else 4, desc.rstrip(":"))
                else:
                    self._note(page, desc)
                continue
            # header-like row inside the table: value cells without any value hint
            if not markers and not looks_like_value(desc) and all(not looks_like_value(v) for _, v in values):
                sub = [""] * len(cells)
                for j, v in values:
                    sub[j] = v
                if desc_col >= 0:
                    sub[desc_col] = desc
                prev = self.state.subheader
                if self._prev_sub and prev and len(prev) == len(sub):  # two-row header: merge
                    sub = [f"{a} {b}".strip() if a != b else a for a, b in zip(prev, sub)]
                self.state.subheader = sub
                self._prev_sub = True
                continue
            self._prev_sub = False
            if desc and not re.search(r"[A-Za-z]{2}", desc):  # amount-range row: bound is a value
                values = [(desc_col, desc)] + values
                desc = "range"
            if markers:
                lvl = _marker_level(markers[-1][1])
                if lvl <= 2:
                    self.state.set(lvl, f"{markers[-1][1]} {desc}")
                    desc_label = ""
                else:
                    desc_label = f"{markers[-1][1]} {desc}"
            else:
                desc_label = desc
            if not desc and self._last_row is not None:
                desc_label = self._last_row.meta.get("description", "") + " (continued)"
            self._row(page, table_id, desc_label, values)

    def _row(self, page: int, table_id: str, desc: str, values: list[tuple[int, str]]) -> None:
        path = self.state.path()
        hdr = self.state.subheader or self.state.header
        cols, flag = [], ""
        for j, v in values:
            name = self._col_name(j)
            if FLAG_COL.search(name) or v.upper() in {"YES", "NO"}:
                flag = flag or v
                continue
            named = j < len(hdr) and bool(hdr[j])
            if not named and re.fullmatch(r"\d+", v):  # page numbers / ids in unlabelled columns
                continue
            cols.append((name, v))
        priced = cols
        if not priced:
            return
        lines = [" > ".join(path + [desc]) if desc else " > ".join(path)]
        for n, v in priced:
            lines.append(f"{n}: {v}")
        if flag:
            lines.append(f"FED/ST applicable: {flag}")
        u = Unit(
            unit_id=f"{self.doc_id}-u{len(self.units):05d}",
            doc_id=self.doc_id,
            family="bank",
            kind="bank_row",
            path=path or ["Schedule of charges"],
            pages=[page],
            text="\n".join(lines),
            meta={"description": desc, "table_id": table_id, "fed_st": flag},
        )
        self.units.append(u)
        self._last_row = u
        entity = " > ".join(path + ([desc] if desc else []))
        for n, v in priced:
            self.metrics.append(
                MetricTuple(
                    entity=f"{self.publisher} | {entity}",
                    metric=n,
                    value=v,
                    unit=unit_of(v),
                    year_or_limit=self.period,
                    chunk_id=u.unit_id,  # rewritten to the child chunk id by the chunker
                    doc_id=self.doc_id,
                    table_id=table_id,
                    page=page,
                )
            )

    def _note(self, page: int, text: str) -> None:
        path = self.state.path() or ["Schedule of charges"]
        self.units.append(
            Unit(
                unit_id=f"{self.doc_id}-u{len(self.units):05d}",
                doc_id=self.doc_id,
                family="bank",
                kind="bank_note",
                path=path,
                pages=[page],
                text=" > ".join(path) + "\n" + text,
            )
        )

    def feed_text(self, page: int, text: str) -> None:
        """Pages (or page parts) without tables: keep paragraphs as notes under the current path."""
        para: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if BOILER.match(line):
                continue
            para.append(line)
        if para and re.search(r"[A-Za-z]{4}", " ".join(para)):
            self._note(page, "\n".join(para))


BOILER = re.compile(
    r"^(Page \d+ of \d+|.*SCHEDULE OF (BANK )?CHARGES.*|Effective from .*|Amount in PKR|[_\W]*)$", re.IGNORECASE
)


def parse_bank_pdf(pdf_path: str, doc_id: str, publisher: str, period: str,
                   skip_pages: set[int] | None = None) -> tuple[list[Unit], list[MetricTuple]]:
    import pdfplumber

    p = BankTableParser(doc_id, publisher, period)
    skip_pages = skip_pages or set()
    with pdfplumber.open(pdf_path) as pdf:
        for i, pg in enumerate(pdf.pages, start=1):
            if i in skip_pages:
                continue
            tables = pg.find_tables()
            boxes = [t.bbox for t in tables]

            def outside(o, boxes=boxes):
                return o.get("object_type") != "char" or not any(
                    b[0] - 1 <= o["x0"] <= b[2] + 1 and b[1] - 1 <= o["top"] <= b[3] + 1 for b in boxes
                )

            loose = pg.filter(outside).extract_text() or ""
            loose = "\n".join(ln for ln in loose.splitlines() if not BOILER.match(ln.strip()))
            if not tables:
                p.feed_text(i, loose)
                continue
            # text above the first table often holds the section title
            top = min(b[1] for b in boxes)
            above = pg.crop((0, 0, pg.width, max(top, 1))).extract_text() or ""
            for ln in above.splitlines():
                ln = ln.strip()
                if BOILER.match(ln):
                    continue
                m = LETTER_HEADING.match(ln)  # Meezan: "A - Import (i) Letter of Credit", "K - ADC Services"
                if m:
                    roman = f" ({m.group(2)})" if m.group(2) else ""
                    p.state.set(1, f"{m.group(1)}{roman} {m.group(3).strip()}")
                    continue
                m = ROMAN_HEADING.match(ln)  # "(xvi) Processing, structuring and advisory"
                if m and 1 in p.state.levels:
                    p.state.set(3, ln)
                    continue
                if (ln.isupper() and 7 < len(ln) < 90 and re.search(r"[A-Z]{4}", ln)
                        and (0 not in p.state.levels or TOP_BANNER.search(ln))):
                    p.state.set(0, ln)
            below = pg.filter(lambda o, top=top: o.get("object_type") != "char" or o["top"] > top)
            loose_below = "\n".join(
                ln for ln in (below.filter(outside).extract_text() or "").splitlines()
                if not BOILER.match(ln.strip())
            )
            for t_idx, t in enumerate(tables):
                p.feed_table(i, t_idx, t.extract())
            if re.search(r"[A-Za-z]{4}", loose_below):
                p.feed_text(i, loose_below)
    return p.units, p.metrics
