"""Page triage: find which pages of each PDF have a usable text layer.

    python -m ingest.triage            # extract (cached) and classify every page
    python -m ingest.triage --force    # re-extract even when the text cache exists

Writes:
- data/processed/text/<doc_id>.json  raw text-layer text per page (git-ignored cache)
- data/processed/triage.csv          one row per page: doc_id, page, n_chars,
                                     body_chars, n_words, ink_ratio, class

Classes:
- text     body_chars >= SCANNED_MAX_BODY_CHARS: the text layer is usable
- scanned  little body text but visible ink: an image of text (scanned Gazette
           pages, form screenshots) that needs OCR
- blank    little body text and almost no ink

Why body text, not raw characters: the Finance Acts are scanned Gazettes with a
printed running header ("THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025 222") on top
of each image, so their scanned pages still have ~48-58 characters. We first remove
the document's repeated header/footer lines (ingest.clean.find_boilerplate) and count
what is left.

Why ink, not image geometry: some scans are placed at ~40% of the page area and
others sit inside Form XObjects whose reported image boxes are 72x72 points, so
image-box coverage misses them. Instead, low-text pages are rendered at 18 dpi and
ink_ratio is the share of pixels darker than 200/255.

Thresholds (chosen from the 26-document results, plotted in
notebooks/01_data_cleaning.ipynb): text pages have hundreds to thousands of body
characters, and after header removal every low-text page has 0-38, so 40 sits in the
gap. Every low-text page in the corpus had ink_ratio >= 0.005 and each one inspected
was an image of text or a form, so pages below MIN_INK are called blank.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path

from ingest.clean import (
    TEXT_CACHE,
    body_chars,
    collapse_whitespace,
    find_boilerplate,
    normalize_unicode,
    strip_boilerplate,
)
from ingest.collector import Manifest

SCANNED_MAX_BODY_CHARS = 40
MIN_INK = 0.003
INK_RENDER_SCALE = 0.25
RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/triage.csv")
COLUMNS = ["doc_id", "page", "n_chars", "body_chars", "n_words", "ink_ratio", "class"]


def classify(body: int, ink: float | None) -> str:
    if body >= SCANNED_MAX_BODY_CHARS:
        return "text"
    return "scanned" if (ink or 0.0) >= MIN_INK else "blank"


def extract_pages(path: Path) -> list[str]:
    """Text-layer text for every page."""
    import pdfplumber

    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
            page.flush_cache()
    return texts


def cached_extract(path: Path, doc_id: str, cache: Path, force: bool = False) -> list[str]:
    file = cache / f"{doc_id}.json"
    if file.exists() and not force:
        return json.loads(file.read_text(encoding="utf-8"))
    texts = extract_pages(path)
    cache.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return texts


def ink_meter(path: Path) -> Callable[[int], float]:
    """Return page -> share of dark pixels, rendering lazily at low resolution."""
    import numpy as np
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))

    def ink(page: int) -> float:
        image = pdf[page - 1].render(scale=INK_RENDER_SCALE, grayscale=True).to_pil()
        return float((np.asarray(image.convert("L")) < 200).mean())

    return ink


def triage_texts(doc_id: str, texts: list[str], ink: Callable[[int], float]) -> list[dict]:
    """Classify pages. ``ink`` is only called for pages with little body text."""
    normalized = [collapse_whitespace(normalize_unicode(t)) for t in texts]
    boilerplate = find_boilerplate(normalized)
    rows = []
    for number, text in enumerate(normalized, start=1):
        body, _ = strip_boilerplate(text, boilerplate)
        n_body = body_chars(body)
        ink_ratio = round(ink(number), 4) if n_body < SCANNED_MAX_BODY_CHARS else None
        rows.append({
            "doc_id": doc_id,
            "page": number,
            "n_chars": body_chars(text),
            "body_chars": n_body,
            "n_words": len(text.split()),
            "ink_ratio": "" if ink_ratio is None else ink_ratio,
            "class": classify(n_body, ink_ratio),
        })
    return rows


def write_rows(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_triage(path: Path = OUT_PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=RAW_DIR / "manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--cache", type=Path, default=TEXT_CACHE)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--force", action="store_true", help="re-extract cached text")
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for doc in Manifest(args.manifest).rows:
        path = args.raw_dir / doc.path
        texts = cached_extract(path, doc.doc_id, args.cache, args.force)
        pages = triage_texts(doc.doc_id, texts, ink_meter(path))
        counts = {c: sum(p["class"] == c for p in pages) for c in ("text", "scanned", "blank")}
        print(f"{doc.doc_id}: {len(pages)} pages, {counts['scanned']} scanned, "
              f"{counts['blank']} blank")
        rows.extend(pages)
    write_rows(rows, args.out)
    scanned = sum(r["class"] == "scanned" for r in rows)
    print(f"wrote {len(rows)} pages ({scanned} scanned) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
