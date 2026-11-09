"""OCR fallback for pages triage classed as "scanned".

    python -m ingest.ocr              # OCR every scanned page not yet cached
    python -m ingest.ocr --doc federal-a17a0c7d2082 --limit 5
    python -m ingest.ocr --workers 6   # parallel

Pages are rendered with pypdfium2 (bundled with pdfplumber) and read with Tesseract.
Output is cached as data/processed/ocr/<doc_id>/<page:04d>.txt, so reruns skip
finished pages. Tesseract is a system install, not a pip package: on Windows,
`winget install UB-Mannheim.TesseractOCR`. Tests mock `run_tesseract`.
"""

from __future__ import annotations

import argparse
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from ingest.clean import OCR_CACHE
from ingest.collector import Manifest
from ingest.triage import OUT_PATH as TRIAGE_PATH
from ingest.triage import RAW_DIR, read_triage

RENDER_DPI = 300
WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def tesseract_cmd() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    return str(WINDOWS_TESSERACT) if WINDOWS_TESSERACT.exists() else None


def render_page(pdf_path: Path, page: int, dpi: int = RENDER_DPI):
    """Render a 1-based page number to a PIL image."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return pdf[page - 1].render(scale=dpi / 72).to_pil()
    finally:
        pdf.close()


def run_tesseract(image) -> str:
    import pytesseract

    cmd = tesseract_cmd()
    if cmd is None:
        raise RuntimeError("Tesseract is not installed")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract.image_to_string(image, lang="eng")


def cache_path(doc_id: str, page: int, cache: Path = OCR_CACHE) -> Path:
    return cache / doc_id / f"{page:04d}.txt"


def ocr_pages(
    jobs: list[tuple[str, Path, int]],
    cache: Path = OCR_CACHE,
    ocr: Callable = run_tesseract,
    render: Callable = render_page,
) -> tuple[int, int]:
    """OCR (doc_id, pdf_path, page) jobs not yet cached. Returns (done, skipped)."""
    done = skipped = 0
    for doc_id, pdf_path, page in jobs:
        out = cache_path(doc_id, page, cache)
        if out.exists():
            skipped += 1
            continue
        text = ocr(render(pdf_path, page))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        done += 1
    return done, skipped


def _ocr_one(job: tuple[str, str, int, str]) -> str:
    doc_id, pdf_path, page, cache = job
    out = cache_path(doc_id, page, Path(cache))
    text = run_tesseract(render_page(Path(pdf_path), page))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return f"{doc_id}:{page}"


def ocr_pages_parallel(
    jobs: list[tuple[str, Path, int]], workers: int, cache: Path = OCR_CACHE
) -> tuple[int, int]:
    """Like ocr_pages, across processes. Each Tesseract runs single-threaded."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    todo = [(d, str(p), n, str(cache)) for d, p, n in jobs
            if not cache_path(d, n, cache).exists()]
    skipped = len(jobs) - len(todo)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(_ocr_one, todo, chunksize=4), start=1):
            if done % 50 == 0:
                print(f"  {done}/{len(todo)} pages", flush=True)
    return done, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=RAW_DIR / "manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--doc", help="only this doc_id")
    parser.add_argument("--limit", type=int, default=0, help="stop after N pages")
    parser.add_argument("--workers", type=int, default=1, help="parallel Tesseract processes")
    args = parser.parse_args(argv)

    if tesseract_cmd() is None:
        print("Tesseract not found; scanned pages stay 'needs_ocr'. See module docstring.")
        return 1
    paths = {d.doc_id: args.raw_dir / d.path for d in Manifest(args.manifest).rows}
    jobs = [
        (r["doc_id"], paths[r["doc_id"]], int(r["page"]))
        for r in read_triage(TRIAGE_PATH)
        if r["class"] == "scanned" and (not args.doc or r["doc_id"] == args.doc)
    ]
    if args.limit:
        jobs = jobs[: args.limit]
    start = time.time()
    if args.workers > 1:
        done, skipped = ocr_pages_parallel(jobs, args.workers)
    else:
        done, skipped = ocr_pages(jobs)
    print(f"OCR: {done} pages done, {skipped} cached, {time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
