"""Structure-aware parsing of statutes (issue #15).

Turns the cleaned page text of an FBR ordinance / rules / Finance Act into ``Unit`` records,
one per sub-section (or per section when it has none), carrying the full heading path
(part / chapter / schedule > section > sub-section) and the pages it spans.

Footnotes of consolidated texts (amendment history) are kept as separate ``footnote`` units
attached to the section they annotate, so they don't break the provision text apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Footnote markers like "4[" sit in front of inserted text: "4[(38A) ...", "1[7B. Tax on ...".
# footnote markers ("4[") and an opening quote of inserted text ('"7E. Tax on deemed income.-')
_MARK = r"[\"“]?(?:\d{1,2}\s?\[\s*)*[\"“]?"
SECTION_RE = re.compile(
    rf"^{_MARK}(?P<num>\d{{1,3}}[A-Z]{{0,4}})[.;:]\s*(?P<title>[A-Z\"'][^\n]{{1,200}})$"
)
# OCR sometimes puts the number alone on a line: "4." then "Amendments of the Customs Act ...-"
SECTION_NUM_ONLY_RE = re.compile(rf"^{_MARK}(?P<num>\d{{1,3}}[A-Z]{{0,4}})[.;:]\s*$")
# heading terminator: ".-", ". -", ".—", "). -" ... a bare hyphen ("non-resident") is not one
SECTION_END_RE = re.compile(r"\.\s*[-–—]+\s*")
SUBSECTION_RE = re.compile(rf"^{_MARK}\((?P<num>\d{{1,3}}[A-Z]{{0,4}})\)\s*")
CLAUSE_RE = re.compile(rf"^{_MARK}\((?P<num>[a-z]{{1,4}}|[ivx]{{1,6}})\)\s*")
# "CHAPTER III" on its own line, or the running header "Chapter I - Preliminary"
CHAPTER_RE = re.compile(
    r"^(?:CHAPTER\s*[-–—]?\s*(?P<num>[IVXLC]+[A-Z]?)\b\.?\s*[-–—:]?\s*(?P<title>[^a-z]*)"
    r"|Chapter\s+(?P<num2>[IVXLC]+[A-Z]?)\s*[-–—]\s*(?P<title2>.+))$"
)
PART_RE = re.compile(r"^PART\s*[-–]?\s*(?P<num>[IVXLC]+[A-Z]?|\d+)\b\.?\s*[-–—:]?\s*(?P<title>[^a-z]*)$")
ORDINALS = (
    "FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH|"
    "THIRTEENTH|FOURTEENTH|FIFTEENTH"
)
SCHEDULE_RE = re.compile(rf"^(?:\d{{1,2}}\[)?(?:THE\s+)?(?P<num>{ORDINALS})\s+SCHEDULE\b(?P<title>[^a-z]{{0,40}})$")
PAGE_NO_END = re.compile(r"\s\d{1,4}\s*$")
FOOTNOTE_START_RE = re.compile(r"^(?P<num>\d{1,3})(?:\s+(?P<rest>.*))?$")
FOOTNOTE_WORDS = re.compile(
    r"\b(substitut|insert|add|omit|Finance|Ordinance|S\.\s?R\.\s?O|Act|w\.e\.f|proviso|words?|"
    r"clause|sub-section|section|re-?number|effective|vide|expression)",
    re.IGNORECASE,
)
RULE_LINE = re.compile(r"_{4,}\s*$")


@dataclass
class Unit:
    unit_id: str
    doc_id: str
    family: str  # "statute" | "bank"
    kind: str  # preamble | section | subsection | footnote | bank_row | bank_note
    path: list[str]
    pages: list[int]
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def section(self) -> str:
        return " > ".join(self.path)

    def to_dict(self) -> dict:
        return {
            "unit_id": self.unit_id,
            "doc_id": self.doc_id,
            "family": self.family,
            "kind": self.kind,
            "path": self.path,
            "section": self.section,
            "pages": self.pages,
            "text": self.text,
            "meta": self.meta,
        }


def _clean_title(t: str) -> str:
    t = RULE_LINE.sub("", t).strip(" .-_–—:")
    t = re.sub(r"\d{1,2}\s?\[", "", t).replace("]", "")
    return re.sub(r"\s+", " ", t).strip()


def match_section(line: str, next_line: str = "") -> tuple[str, str] | None:
    """Return (number, title) when ``line`` opens a section like ``149. Salary.-(1) ...``.

    A heading needs the ``.-`` / ``. -`` / em-dash terminator on this line or the next one;
    numbered form fields ("1. Investor's Name") and table rows don't have it.
    """
    m = SECTION_RE.match(line.strip())
    if not m:
        m2 = SECTION_NUM_ONLY_RE.match(line.strip())
        if m2 and re.match(r"^[A-Z][a-z]", next_line.strip()):
            end = SECTION_END_RE.search(next_line)
            if end and end.start() < 200:
                return m2.group("num"), _clean_title(next_line[: end.start()])
        return None
    title = m.group("title")
    end = SECTION_END_RE.search(title)
    if end is None:
        joined = title + " " + next_line.strip()
        end = SECTION_END_RE.search(joined)
        if end is None or end.start() > 220:
            return None
        title = joined
    head = title[: end.start()]
    if len(head) < 3 or not re.search(r"[a-z]{3}", head):
        return None
    return m.group("num"), _clean_title(head)


def _is_footnote_start(line: str, nxt: str) -> bool:
    m = FOOTNOTE_START_RE.match(line.strip())
    if not m:
        return False
    rest = (m.group("rest") or "") + " " + nxt
    if not FOOTNOTE_WORDS.search(rest[:200]):
        return False
    # "(1)"-style numbering, "149. Salary" and money ("100 Rs") are not footnotes.
    return not re.match(r"^\d{1,3}\s*[.)%]", line.strip())


class StatuteParser:
    """Line-by-line state machine over a document's usable pages."""

    def __init__(self, doc_id: str, doc_title: str, footnotes: bool, monotonic: bool = False):
        self.monotonic = monotonic
        self._last_num = 0
        self.doc_id = doc_id
        self.doc_title = doc_title
        self.footnotes = footnotes
        self.container: list[str] = []  # [part/chapter/schedule labels]
        self.section: str | None = None
        self.subsection: str | None = None
        self.units: list[Unit] = []
        self._buf: list[str] = []
        self._pages: list[int] = []
        self._kind = "preamble"
        self._fn_buf: list[str] = []
        self._fn_pages: list[int] = []

    # -- emission -------------------------------------------------------------------------
    def _path(self) -> list[str]:
        p = list(self.container)
        if self.section:
            p.append(self.section)
        if self.subsection:
            p.append(self.subsection)
        return p or ["Preamble"]

    def _flush(self) -> None:
        text = "\n".join(self._buf).strip()
        if text and re.search(r"[A-Za-z]{3}", text):
            self.units.append(
                Unit(
                    unit_id=f"{self.doc_id}-u{len(self.units):05d}",
                    doc_id=self.doc_id,
                    family="statute",
                    kind=self._kind,
                    path=self._path(),
                    pages=sorted(set(self._pages)),
                    text=text,
                )
            )
        self._buf, self._pages = [], []

    def _flush_footnotes(self) -> None:
        text = "\n".join(self._fn_buf).strip()
        if text:
            p = list(self.container) + ([self.section] if self.section else []) + ["footnotes"]
            self.units.append(
                Unit(
                    unit_id=f"{self.doc_id}-u{len(self.units):05d}",
                    doc_id=self.doc_id,
                    family="statute",
                    kind="footnote",
                    path=p,
                    pages=sorted(set(self._fn_pages)),
                    text=text,
                )
            )
        self._fn_buf, self._fn_pages = [], []

    # -- feeding --------------------------------------------------------------------------
    def feed_page(self, page: int, text: str) -> None:
        lines = [ln.rstrip() for ln in text.splitlines()]
        in_footnotes = False
        for i, raw in enumerate(lines):
            line = raw.strip()
            if not line or line in {".", "..", "...", "...."}:
                continue
            nxt = next((ln for ln in lines[i + 1 : i + 3] if ln.strip()), "")
            if self.footnotes and not in_footnotes and i > 3 and _is_footnote_start(line, nxt):
                in_footnotes = True
            if in_footnotes:
                self._fn_buf.append(line)
                self._fn_pages.append(page)
                continue
            self._feed_line(page, line, nxt)
        self._flush_footnotes()

    def _set_container(self, level: str, label: str) -> None:
        # chapter/part/schedule replace each other at the same level; a schedule resets all.
        # The Ordinance nests Chapter > Part; a Schedule starts a new top-level container.
        order = {"schedule": 0, "chapter": 1, "part": 2}
        keep = [c for c in self.container if order[c.split(":", 1)[0]] < order[level]]
        if level == "chapter":
            keep = []  # chapters live outside schedules
        self.container = keep + [f"{level}:{label}"]

    def _feed_line(self, page: int, line: str, nxt: str) -> None:
        in_schedule = any(c.startswith("schedule:") for c in self.container)
        for level, rx in (("schedule", SCHEDULE_RE), ("chapter", CHAPTER_RE), ("part", PART_RE)):
            m = rx.match(line)
            # amending acts quote whole chapters of other laws: only schedules open containers there
            if m and self.monotonic and self.section and level != "schedule" and not in_schedule:
                continue
            if m and len(line) < 140:
                gd = m.groupdict()
                num = gd.get("num") or gd.get("num2") or ""
                title = _clean_title(gd.get("title") or gd.get("title2") or "")
                label = num.title() if level == "schedule" else num
                label = f"{label} {title}".strip() if title else label
                new = f"{level}:{label}"
                if new in self.container:  # running page header, same container
                    return
                same_num = [c for c in self.container
                            if c.startswith(level + ":") and c.split(":", 1)[1].split()[0] == label.split()[0]]
                if same_num:
                    return
                self._flush()
                self._set_container(level, label)
                self.section = self.subsection = None
                self._kind = "preamble"
                self._buf.append(line)
                self._pages.append(page)
                return
        sec = match_section(line, nxt)
        if sec and self.monotonic and in_schedule:
            sec = None  # numbered tariff lines in an amending act's schedules are not sections
        if sec and self.monotonic:
            n = int(re.match(r"\d+", sec[0]).group(0))
            if self._last_num and not (self._last_num < n <= self._last_num + 3):
                sec = None  # quoted section of the amended law, not a section of this act
            else:
                self._last_num = n
        if sec:
            self._flush()
            self.section = f"s.{sec[0]} {sec[1]}"
            self.subsection = None
            self._kind = "section"
            parts = SECTION_END_RE.split(line, maxsplit=1)
            sub = SUBSECTION_RE.match(parts[1].strip()) if len(parts) > 1 else None
            if sub:
                self.subsection = f"({sub.group('num')})"
                self._kind = "subsection"
            self._buf.append(line)
            self._pages.append(page)
            return
        sub = SUBSECTION_RE.match(line)
        if sub and self.section:
            self._flush()
            self.subsection = f"({sub.group('num')})"
            self._kind = "subsection"
        self._buf.append(line)
        self._pages.append(page)

    def finish(self) -> list[Unit]:
        self._flush()
        self._flush_footnotes()
        return self.units


def is_toc_page(text: str) -> bool:
    """Table-of-contents pages: many lines end in a page number."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    hits = sum(1 for ln in lines if PAGE_NO_END.search(ln))
    return hits >= 6 and hits >= 0.3 * len(lines)


def parse_statute(doc_id: str, title: str, pages: list[tuple[int, str]], footnotes: bool,
                  monotonic: bool = False) -> list[Unit]:
    """``monotonic``: amending acts number their own sections 1, 2, 3...; any other section number
    inside them belongs to the quoted text of the law being amended."""
    p = StatuteParser(doc_id, title, footnotes=footnotes, monotonic=monotonic)
    front = max(3, int(len(pages) * 0.08))
    for idx, (page, text) in enumerate(pages):
        if idx < front and is_toc_page(text):
            continue
        p.feed_page(page, text)
    return p.finish()
