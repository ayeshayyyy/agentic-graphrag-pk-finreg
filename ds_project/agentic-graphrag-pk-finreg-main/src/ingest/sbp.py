"""Structure for State Bank of Pakistan documents (issues #7, #16).

Prudential Regulations booklets (Corporate/Commercial, Consumer, SME):

    PART - A / D E F I N I T I O N S          -> path ["Definitions"]
    PART - B / R E G U L A T I O N S
    REGULATIONS FOR CREDIT CARDS               -> optional group level
    REGULATION R-1 / EXPOSURE LIMITS           -> "Regulation R-1 Exposure Limits"
    REGULATION – 2 / CUSTOMER DUE DILIGENCE    -> "Regulation 2 Customer due diligence" (AML/CFT/CPF)
    PILLAR 3: ... / 3.1.2 Customer Mobility    -> group + section (Business Conduct & FTC framework)
    Regulation R-1: SME Finance Strategy       -> (SME booklet style, title on the same line)
    1. Single Obligor/Group Limit              -> numbered paragraph "(1)"
    ANNEXURE-I                                 -> "Annexure I"

Regulation titles missing from the body (the Consumer booklet's credit card and auto regulations)
come from the table of contents. Numbered paragraphs are accepted only in sequence (1, 2, 3...), so
wrapped lines that start with a number do not split a paragraph.

Circulars (web pages saved as PDF and OCR'd): the page chrome before the "Home > Circulars"
breadcrumb is dropped; the text is split into its numbered paragraphs under the circular's name.
"""

from __future__ import annotations

import re

from .structure import Unit, is_toc_page

PART_RE = re.compile(r"^PART\s*[-–]?\s*(?P<num>[A-C]|I{1,3}V?|ll)\s*(?::\s*(?P<title>.+))?$", re.IGNORECASE)
REG_RE = re.compile(r"^REGULATION\s*[-–]?\s*(?:(?P<num>[ROG])\s*[-–]\s*)?(?P<n>\d{1,3})\s*$")
REG_INLINE_RE = re.compile(r"^Regulation\s+(?P<num>[ROG])\s*[-–]\s*(?P<n>\d{1,2})\s*:\s*(?P<title>.+)$")
TOC_REG_RE = re.compile(r"^Regulation\s+(?P<num>[ROG]-\d{1,2})\s+(?P<title>.+?)[.\s]*\d{1,3}\s*$")
GROUP_RE = re.compile(r"^REGULATIONS FOR\s+(?P<title>[A-Z][A-Z /&,-]+)$")
ANNEX_RE = re.compile(r"^ANNEXURE\s*[-–]?\s*(?P<num>(?:CF\s*-\s*)?[IVX]+|\d{1,2}[A-Z]?(?:\.\d)?)\b", re.IGNORECASE)
PILLAR_RE = re.compile(r"^(?:PILLAR|Pillar)\s*(?P<n>\d{1,2})\s*[:.\-–]\s*(?P<title>.+)$")
DECIMAL_RE = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){1,2})\s+(?P<title>[A-Z][^.;]{2,90})$")  # "3.1.2 Customer Mobility"
DEFS_RE = re.compile(r"^DEFINI\w*$")
PARA_RE = re.compile(r"^(?P<n>\d{1,2})[.)]\s+\S")  # "1. ..." or "1) ..."
LEADER_RE = re.compile(r"\.{5,}\s*[ivxl\d]*\s*$")  # contents line with dot leaders
TEAM_RE = re.compile(r"^\s*THE TEAM\b", re.IGNORECASE)  # staff contact page: no regulatory content
BREADCRUMB_RE = re.compile(r"^Home\b.*Circulars", re.IGNORECASE)


def _spaced(s: str) -> str:
    """'D E F I N I T I O N S' -> 'DEFINITIONS'."""
    return re.sub(r"(?<=\b[A-Z]) (?=[A-Z]\b)", "", s.strip())


ACRONYMS = {a.upper(): a for a in ("FE", "SME", "SMEs", "DFI", "DFIs", "NBFC", "NBFCs", "TFCs", "CIB", "PRs",
                                    "CNIC", "NOC", "BOD", "L/C", "Pakistan", "AML", "CFT", "CPF", "CDD",
                                    "EDD", "PEPs", "NGO", "NPO", "STRs", "CTRs", "MVTS", "UNSC", "ATA", "FTC",
                                    "KFS", "FIs", "SBP", "EMIs", "PSOs", "PSPs", "BC&FRF", "SECP", "FBR")}


def is_caps(line: str) -> bool:
    """A heading line in capitals; tolerates plural acronyms like 'DFIs'."""
    letters = [c for c in line if c.isalpha()]
    return (len(letters) >= 4 and line[:1].isupper() and not PARA_RE.match(line)
            and sum(c.isupper() for c in letters) >= 0.85 * len(letters))


def _title(s: str) -> str:
    """Sentence case for headings set in capitals, keeping acronyms."""
    s = s.strip(" .:-–")
    if not is_caps(s):
        return s
    def word(w: str, first: bool) -> str:
        if "/" in w and w.upper() not in ACRONYMS:  # "BANKS/DFIs", "TFCs/SUKUK"
            return "/".join(word(p, first and i == 0) for i, p in enumerate(w.split("/")))
        core = re.sub(r"[^A-Za-z/]", "", w)
        if core.upper() in ACRONYMS:
            return w.replace(core, ACRONYMS[core.upper()])
        return w.capitalize() if first else w.lower()

    return " ".join(word(w, i == 0) for i, w in enumerate(s.split()))


def _more(piece: str) -> str:
    """A heading's continuation line: lower-case its first word unless it is an acronym."""
    first = piece.split(" ", 1)[0]
    return piece if re.sub(r"[^A-Za-z/]", "", first).upper() in ACRONYMS else piece[:1].lower() + piece[1:]


def toc_titles(pages: list[tuple[int, str]]) -> dict[str, str]:
    """'R-12' -> 'Minimum down payment' from the table of contents (first pages only)."""
    out: dict[str, str] = {}
    for _, text in pages[:6]:
        for ln in text.splitlines():
            m = TOC_REG_RE.match(ln.strip().replace("..", " "))
            if m:
                out.setdefault(m.group("num"), re.sub(r"[.\s]+$", "", m.group("title")).strip(" :."))
    return out


class _Builder:
    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id
        self.units: list[Unit] = []
        self.path: list[str] = ["Preamble"]
        self.kind = "preamble"
        self.lines: list[str] = []
        self.pages: list[int] = []
        self.n = 0

    def flush(self) -> None:
        text = "\n".join(self.lines).strip()
        if text:
            self.n += 1
            self.units.append(Unit(unit_id=f"{self.doc_id}-u{self.n:05d}", doc_id=self.doc_id, family="statute",
                                   kind=self.kind, path=list(self.path), pages=sorted(set(self.pages)), text=text))
        self.lines, self.pages = [], []

    def start(self, path: list[str], kind: str) -> None:
        self.flush()
        self.path, self.kind = path, kind

    def add(self, page: int, line: str) -> None:
        self.lines.append(line)
        self.pages.append(page)


def parse_sbp_regulation(doc_id: str, pages: list[tuple[int, str]]) -> list[Unit]:
    titles = toc_titles(pages)
    b = _Builder(doc_id)
    part: list[str] = []      # ["Definitions"] / ["Regulations"] / ["Annexures"] ...
    group: list[str] = []     # ["Regulations for Credit Cards"]
    reg: list[str] = []       # ["Regulation R-1 Exposure Limits"]
    last_num: dict[str, int] = {}
    para = 0
    pending = ""              # "part" | "group" | "title": the next caps line(s) continue a heading
    toc_title = ""
    pillars = False           # BC&FRF style: "PILLAR 3: ..." groups with "3.1.2 Title" sections
    for page, text in pages:
        if is_toc_page(text) or TEAM_RE.match(text):
            continue
        for raw in text.splitlines():
            ln = raw.strip()
            if not ln or LEADER_RE.search(ln):
                continue
            heading = REG_RE.match(ln) or REG_INLINE_RE.match(ln) or PART_RE.match(ln) or ANNEX_RE.match(ln) or PILLAR_RE.match(ln)
            if pending and is_caps(ln) and not heading and not PARA_RE.match(ln):
                piece = _title(_spaced(ln))
                if pending == "part":
                    part = [piece] if not part or part[0].startswith("Part ") else [part[0] + " " + _more(piece)]
                    b.path = part
                elif pending == "group":
                    group = [group[0] + " " + _more(piece)]
                    b.path = part + group
                else:
                    first = reg[0].count(" ") == 1  # still just "Regulation R-1"
                    reg = [reg[0] + " " + (piece if first else _more(piece))]
                    b.path = part + group + reg
                b.add(page, ln)
                continue
            if pending == "title" and reg[0].count(" ") == 1 and toc_title:
                reg = [f"{reg[0]} {toc_title}"]  # no heading line in the body: use the contents title
                b.path = part + group + reg
            pending = ""
            m = PART_RE.match(ln)
            if m:
                num = "II" if m.group("num") == "ll" else m.group("num").upper()  # OCR/typeset "ll"
                title = m.group("title")
                part, group, reg, para = [_title(title) if title else f"Part {num}"], [], [], 0
                b.start(part, "section")
                b.add(page, ln)
                pending = "" if title else "part"
                continue
            if DEFS_RE.match(ln):
                part, group, reg, para = ["Definitions"], [], [], 0
                b.start(part, "section")
                b.add(page, ln)
                continue
            m = PILLAR_RE.match(ln)
            if m and is_caps(m.group("title")):  # not "Pillar 1- Governance ... shall be referred."
                pillars = True
                group, reg, para = [f"Pillar {m.group('n')} {_title(m.group('title'))}"], [], 0
                b.start(part + group, "section")
                b.add(page, ln)
                continue
            m = DECIMAL_RE.match(ln) if pillars else None
            if m and (is_caps(m.group("title")) or len(m.group("title").split()) <= 8):
                reg, para = [f"{m.group('num')} {_title(m.group('title'))}"], 0
                b.start(part + group + reg, "section")
                b.add(page, ln)
                continue
            m = GROUP_RE.match(ln)
            if m:
                group, reg, para = [_title(m.group("title"))], [], 0
                b.start(part + group, "section")
                b.add(page, ln)
                pending = "group"
                continue
            m = REG_RE.match(ln) or REG_INLINE_RE.match(ln)
            if m:
                letter, n = m.group("num") or "", int(m.group("n"))
                prev = last_num.get(letter, 0)
                if n > prev + 5 and str(n).startswith(str(prev + 1)):  # "R-51": footnote mark 1 glued on
                    n = prev + 1
                last_num[letter] = n
                num = f"{letter}-{n}" if letter else str(n)
                inline = m.groupdict().get("title")
                toc_title = titles.get(num, "")
                reg, para = [f"Regulation {num} {_title(inline)}" if inline else f"Regulation {num}"], 0
                b.start(part + group + reg, "section")
                b.add(page, ln)
                pending = "" if inline else "title"
                continue
            m = ANNEX_RE.match(ln)
            if m and len(ln.split()) <= 6:
                num = re.sub(r"\s+", "", m.group("num"))
                part, group, reg, para = ["Annexures"], [], [f"Annexure {num}"], 0
                b.start(part + reg, "section")
                b.add(page, ln)
                continue
            m = PARA_RE.match(ln)
            if m and part and int(m.group("n")) in (para + 1, 1) and not (para and int(m.group("n")) == 1
                                                                            and not reg):
                para = int(m.group("n"))
                b.start(part + group + reg + [f"({para})"], "subsection")
            b.add(page, ln)
    b.flush()
    return b.units


def circular_name(title: str) -> str:
    """'BPRD Circular No. 13 of 2016: Regulation R-8 ...' -> 'BPRD Circular No. 13 of 2016'."""
    return title.split(":", 1)[0].strip()


def parse_sbp_circular(doc_id: str, title: str, pages: list[tuple[int, str]]) -> list[Unit]:
    b = _Builder(doc_id)
    name = circular_name(title)
    b.path, b.kind = [name], "section"
    para = 1
    for page, text in pages:
        lines = [ln.strip() for ln in text.splitlines()]
        start = next((i for i, ln in enumerate(lines) if BREADCRUMB_RE.match(ln)), -1)
        for ln in lines[start + 1:]:
            if not ln:
                continue
            m = PARA_RE.match(ln)
            if m and int(m.group("n")) == para + 1:
                para += 1
                b.start([name, f"({para})"], "subsection")
            b.add(page, ln)
    b.flush()
    return b.units
