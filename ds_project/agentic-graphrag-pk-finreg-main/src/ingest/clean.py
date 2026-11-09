"""Text cleaning for extracted PDF pages.

    python -m ingest.clean

Reads the page text cache written by ingest.triage (plus OCR text for scanned pages)
and writes:

- data/processed/pages.jsonl   one row per page with raw and clean text (git-ignored:
                               it contains document text)
- data/processed/documents.csv one row per document: manifest metadata plus page,
                               character, token, year and duplicate statistics

Every cleaning step is a small pure function so it can be tested and shown in
notebooks/01_data_cleaning.ipynb.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

PROCESSED = Path("data/processed")
TEXT_CACHE = PROCESSED / "text"
OCR_CACHE = PROCESSED / "ocr"

# Lines in the first/last EDGE_LINES of a page are header/footer candidates. A candidate
# is boilerplate when its key appears on at least BOILERPLATE_SHARE of the document's
# pages. Running headers often alternate between odd and even pages, and OCR splits one
# header into several spellings, so the share is well below one half.
EDGE_LINES = 3
BOILERPLATE_SHARE = 0.2
MIN_PAGES_FOR_BOILERPLATE = 4

_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
_PUNCT = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-", "\u2015": "-",
    "\u00a0": " ", "\u2009": " ", "\u200b": "", "\ufeff": "", "\u00ad": "",
    "\u2022": "*", "\uf0b7": "*", "\uf0a7": "*",
}
_PAGE_NUMBER = re.compile(
    r"^\s*(page\s*)?[-\[(|]?\s*\d{1,4}\s*(of\s*\d{1,4})?\s*[-\])|]?\s*$", re.IGNORECASE
)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def normalize_unicode(text: str) -> str:
    """NFKC, expand ligatures, unify quotes, dashes, spaces and bullets."""
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _PUNCT.items():
        text = text.replace(src, dst)
    return text


def join_hyphenation(text: str) -> str:
    """Join a word split across a line break: 'regu-\\nlation' -> 'regulation'."""
    return _HYPHEN_BREAK.sub(r"\1\2", text)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of spaces within lines and drop blank lines."""
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def mask_line(line: str) -> str:
    """Line key for repeat detection: lowercase, digits masked, spaces collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.lower())).strip()


def line_key(line: str) -> str:
    """Repeat-detection key that survives word order and OCR noise.

    Lines with at least two distinct words of 3+ letters are keyed by their sorted word
    set, so "PART I] THE GAZETTE OF PAKISTAN ... 219" and "218 THE GAZETTE OF PAKISTAN
    ... [PART I" share a key. Shorter lines ("Page 3 of 9", "12") use mask_line.
    """
    words = sorted(set(re.findall(r"[a-z]{3,}", line.lower())))
    return "w:" + " ".join(words) if len(words) >= 2 else mask_line(line)


def find_boilerplate(pages: Sequence[str]) -> set[str]:
    """Keys of header/footer lines that repeat across a document's pages."""
    if len(pages) < MIN_PAGES_FOR_BOILERPLATE:
        return set()
    counts: Counter[str] = Counter()
    for text in pages:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        edges = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
        counts.update({line_key(ln) for ln in edges})
    floor = max(2, BOILERPLATE_SHARE * len(pages))
    return {key for key, n in counts.items() if n >= floor and key}


def is_boilerplate(line: str, boilerplate: set[str]) -> bool:
    """True for a known key, or a 3+ word line whose words are all in one boilerplate
    line (an OCR fragment of a running header, e.g. a wrapped half)."""
    key = line_key(line)
    if key in boilerplate:
        return True
    if not key.startswith("w:"):
        return False
    words = set(key[2:].split())
    if len(words) < 3:
        return False
    return any(k.startswith("w:") and words <= set(k[2:].split()) for k in boilerplate)


def strip_boilerplate(text: str, boilerplate: set[str]) -> tuple[str, int]:
    """Remove boilerplate lines from the page edges and lone page numbers.

    Returns the cleaned text and the number of lines removed.
    """
    lines = text.splitlines()
    keep, removed = [], 0
    last = len(lines) - 1
    for i, line in enumerate(lines):
        at_edge = i < EDGE_LINES or i > last - EDGE_LINES
        if at_edge and (_PAGE_NUMBER.match(line) or is_boilerplate(line, boilerplate)):
            removed += 1
            continue
        keep.append(line)
    return "\n".join(keep), removed


def clean_page(text: str, boilerplate: set[str]) -> tuple[str, int]:
    """Full pipeline for one page. Returns clean text and boilerplate lines removed."""
    text = normalize_unicode(text)
    text = collapse_whitespace(text)
    text, removed = strip_boilerplate(text, boilerplate)
    text = join_hyphenation(text)
    return text, removed


def body_chars(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def count_tokens(text: str) -> int:
    """Approximate token count. Uses tiktoken when installed, else words * 1.3."""
    try:
        import tiktoken

        return len(_encoder(tiktoken).encode(text))
    except ImportError:
        return round(len(text.split()) * 1.3)


_ENC = None


def _encoder(tiktoken):
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC


def guess_year(version_date: str, title: str, text: str) -> str:
    """Document year from the manifest date, else the title, else the most common year
    in the first pages of text."""
    for source in (version_date, title):
        match = _YEAR.search(source or "")
        if match:
            return match.group(1)
    years = Counter(_YEAR.findall(text[:20000]))
    return years.most_common(1)[0][0] if years else ""


def normalize_doc_type(doc_type: str) -> str:
    return re.sub(r"[\s_]+", "-", doc_type.strip().lower())


def shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(" ".join(words[i : i + k])) for i in range(max(0, len(words) - k + 1))}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_WORD = re.compile(r"[a-z]{3,}")
OCR_MIN_VALID = 0.6


def build_vocabulary(texts: Iterable[str], min_count: int = 2) -> set[str]:
    """Words (3+ letters, lowercased) seen at least min_count times in the texts."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(_WORD.findall(text.lower()))
    return {w for w, n in counts.items() if n >= min_count}


def word_validity(text: str, vocabulary: set[str]) -> float | None:
    """Share of a page's words that are in the vocabulary: an OCR quality score.

    The vocabulary comes from the corpus's own text-layer pages, so legal and banking
    terms count as valid. None when the page has fewer than 20 words.
    """
    words = _WORD.findall(text.lower())
    if len(words) < 20:
        return None
    return sum(w in vocabulary for w in words) / len(words)


# ---------------------------------------------------------------------------- caches


def load_text_cache(doc_id: str, cache: Path = TEXT_CACHE) -> list[str]:
    path = cache / f"{doc_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_ocr(doc_id: str, page: int, cache: Path = OCR_CACHE) -> str | None:
    path = cache / doc_id / f"{page:04d}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None


# ---------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    from ingest.collector import Manifest
    from ingest.triage import OUT_PATH as TRIAGE_PATH
    from ingest.triage import read_triage

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    args = parser.parse_args(argv)

    manifest = Manifest(args.manifest)
    triage = {(r["doc_id"], int(r["page"])): r for r in read_triage(TRIAGE_PATH)}
    out_pages = args.out_dir / "pages.jsonl"
    doc_rows, doc_shingles, all_pages = [], {}, []

    for doc in manifest.rows:
        raw_pages = load_text_cache(doc.doc_id)
        sources, merged = [], []
        for number, text in enumerate(raw_pages, start=1):
            cls = triage[(doc.doc_id, number)]["class"]
            ocr = load_ocr(doc.doc_id, number) if cls == "scanned" else None
            if ocr is not None:
                # OCR reads the whole image, printed header included, so it
                # replaces the header-only text layer instead of adding to it.
                sources.append("ocr")
                merged.append(ocr)
            else:
                sources.append("needs_ocr" if cls == "scanned" else cls)
                merged.append(text)
        normalized = [collapse_whitespace(normalize_unicode(t)) for t in merged]
        boilerplate = find_boilerplate(normalized)

        removed_total = 0
        for number, (raw, source) in enumerate(zip(merged, sources, strict=True), start=1):
            clean, removed = clean_page(raw, boilerplate)
            removed_total += removed
            all_pages.append({
                "doc_id": doc.doc_id, "page": number, "source": source,
                "raw_chars": body_chars(raw), "clean_chars": body_chars(clean),
                "tokens": count_tokens(clean), "boilerplate_removed": removed,
                "ocr_valid_share": None, "low_quality": False,
                "raw_text": raw, "clean_text": clean,
            })
        doc_rows.append({
            "doc_id": doc.doc_id,
            "regulator": doc.regulator,
            "publisher": doc.publisher,
            "title": doc.title,
            "doc_type": normalize_doc_type(doc.doc_type),
            "version_date": doc.version_date,
            "acquired_via": doc.acquired_via,
            "page_count": len(raw_pages),
            "scanned_pages": sources.count("ocr") + sources.count("needs_ocr"),
            "ocr_pages": sources.count("ocr"),
            "needs_ocr_pages": sources.count("needs_ocr"),
            "boilerplate_lines_removed": removed_total,
            "raw_chars": sum(body_chars(t) for t in merged),
            "missing_fields": ";".join(
                f for f in ("version_date", "title", "source_url", "doc_type")
                if not getattr(doc, f)
            ),
        })
        print(f"{doc.doc_id}: {len(raw_pages)} pages, {removed_total} boilerplate lines")

    # OCR quality: score OCR pages against the vocabulary of the text-layer pages.
    vocabulary = build_vocabulary(p["clean_text"] for p in all_pages if p["source"] == "text")
    for page in all_pages:
        if page["source"] == "ocr":
            share = word_validity(page["clean_text"], vocabulary)
            page["ocr_valid_share"] = None if share is None else round(share, 3)
            page["low_quality"] = share is None or share < OCR_MIN_VALID

    with out_pages.open("w", encoding="utf-8") as handle:
        for page in all_pages:
            handle.write(json.dumps(page, ensure_ascii=False) + "\n")

    by_doc: dict[str, list[dict]] = {}
    for page in all_pages:
        by_doc.setdefault(page["doc_id"], []).append(page)
    for row in doc_rows:
        pages = by_doc[row["doc_id"]]
        usable = [p["clean_text"] for p in pages if not p["low_quality"]]
        full = "\n".join(usable)
        doc_shingles[row["doc_id"]] = shingles(full)
        scores = [p["ocr_valid_share"] for p in pages if p["ocr_valid_share"] is not None]
        row.update({
            "year": guess_year(row["version_date"], row["title"], full),
            "low_quality_ocr_pages": sum(p["low_quality"] for p in pages),
            "ocr_mean_valid_share": round(sum(scores) / len(scores), 3) if scores else "",
            "empty_pages": sum(not p["clean_text"].strip() for p in pages),
            "usable_pages": len(usable),
            "clean_chars": body_chars(full),
            "clean_tokens": sum(p["tokens"] for p in pages if not p["low_quality"]),
        })

    ids = list(doc_shingles)
    for row in doc_rows:
        best, best_id = 0.0, ""
        for other in ids:
            if other == row["doc_id"]:
                continue
            sim = jaccard(doc_shingles[row["doc_id"]], doc_shingles[other])
            if sim > best:
                best, best_id = sim, other
        row["near_dup_max_sim"] = round(best, 3)
        row["near_dup_of"] = best_id if best >= 0.8 else ""

    with (args.out_dir / "documents.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(doc_rows[0]))
        writer.writeheader()
        writer.writerows(doc_rows)
    print(f"wrote {out_pages} and {args.out_dir / 'documents.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
