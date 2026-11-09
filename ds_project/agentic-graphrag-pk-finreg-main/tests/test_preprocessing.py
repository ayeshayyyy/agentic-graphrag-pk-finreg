"""Triage, OCR caching and text cleaning, on generated PDFs and strings.

CI never needs the real corpus or Tesseract: OCR and rendering are mocked.
"""

from pathlib import Path

import pytest

from ingest import clean
from ingest.ocr import cache_path, ocr_pages
from ingest.triage import classify, extract_pages, triage_texts

fpdf = pytest.importorskip("fpdf")


def make_pdf(path: Path, pages: list[str]) -> Path:
    pdf = fpdf.FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    pdf.output(str(path))
    return path


# ---------------------------------------------------------------- triage


def test_classify_uses_body_chars_and_ink():
    assert classify(500, None) == "text"
    assert classify(5, 0.08) == "scanned"
    assert classify(5, 0.0) == "blank"


def test_extract_pages_reads_text_layer(tmp_path):
    path = make_pdf(tmp_path / "a.pdf", ["Schedule of charges " * 20, ""])
    texts = extract_pages(path)
    assert len(texts) == 2
    assert "Schedule of charges" in texts[0]
    assert texts[1].strip() == ""


def test_ink_meter_on_generated_pdf(tmp_path):
    from ingest.triage import ink_meter

    path = make_pdf(tmp_path / "b.pdf", ["word " * 400, ""])
    ink = ink_meter(path)
    assert ink(1) > ink(2)
    assert ink(2) < 0.003


def test_header_only_scan_pages_are_scanned():
    header = "THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025 {n}"
    texts = [header.format(n=200 + i) for i in range(6)]
    texts[0] += "\n" + "ACT NO. XIX OF 2025 to give effect to the financial proposals " * 5
    asked = []
    rows = triage_texts("doc", texts, lambda page: asked.append(page) or 0.08)
    assert rows[0]["class"] == "text"
    assert all(r["class"] == "scanned" for r in rows[1:])
    assert rows[1]["n_chars"] > rows[1]["body_chars"]
    assert asked == [2, 3, 4, 5, 6]  # ink is only measured on low-text pages


# ---------------------------------------------------------------- OCR cache


def test_ocr_pages_caches_and_skips(tmp_path):
    calls = []

    def fake_ocr(image):
        calls.append(image)
        return f"ocr text {image}"

    jobs = [("doc", tmp_path / "x.pdf", 1), ("doc", tmp_path / "x.pdf", 2)]
    done, skipped = ocr_pages(jobs, cache=tmp_path, ocr=fake_ocr, render=lambda p, n: n)
    assert (done, skipped) == (2, 0)
    assert cache_path("doc", 2, tmp_path).read_text(encoding="utf-8") == "ocr text 2"
    done, skipped = ocr_pages(jobs, cache=tmp_path, ocr=fake_ocr, render=lambda p, n: n)
    assert (done, skipped) == (0, 2)
    assert len(calls) == 2


# ---------------------------------------------------------------- cleaning


def test_normalize_unicode():
    assert clean.normalize_unicode("ﬁnance “fee” – Rs. 500") == (
        'finance "fee" - Rs. 500'
    )


def test_join_hyphenation():
    assert clean.join_hyphenation("prudential regu-\nlations") == "prudential regulations"


def test_collapse_whitespace():
    assert clean.collapse_whitespace("  a   b \n\n\t c ") == "a b\nc"


def test_boilerplate_found_and_stripped():
    items = ["cheque", "card", "locker", "transfer", "statement", "draft", "sms", "atm"]
    pages = [f"HBL Schedule of Charges Jan-Jun 2026\n{item} fee Rs. {i}00\n"
             f"{item} conditions apply\nPage {i} of 9" for i, item in enumerate(items, start=1)]
    boilerplate = clean.find_boilerplate(pages)
    assert clean.line_key("HBL Schedule of Charges Jan-Jun 2026") in boilerplate
    text, removed = clean.strip_boilerplate(pages[2], boilerplate)
    assert text == "locker fee Rs. 300\nlocker conditions apply"
    assert removed == 2


def test_boilerplate_needs_enough_pages():
    assert clean.find_boilerplate(["same header\nx", "same header\ny"]) == set()


def test_alternating_running_headers_are_boilerplate():
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
    pages = []
    for i, word in enumerate(words):
        head = f"PART I] THE GAZETTE {i}" if i % 2 else f"{i} THE GAZETTE [PART I"
        pages.append(f"{head}\nsection {word}")
    boilerplate = clean.find_boilerplate(pages)
    assert clean.strip_boilerplate(pages[3], boilerplate)[0] == "section delta"
    assert clean.strip_boilerplate(pages[4], boilerplate)[0] == "section epsilon"


def test_guess_year_priority():
    assert clean.guess_year("2026-06-30", "Act 2001", "") == "2026"
    assert clean.guess_year("", "Finance Act 2025", "") == "2025"
    assert clean.guess_year("", "Schedule", "rates 2024 ... 2024 ... 2019") == "2024"
    assert clean.guess_year("", "", "no years") == ""


def test_normalize_doc_type():
    assert clean.normalize_doc_type(" Schedule_of Charges ") == "schedule-of-charges"


def test_near_duplicate_similarity():
    a = clean.shingles("account maintenance fee is rupees five hundred per month " * 3)
    b = clean.shingles("account maintenance fee is rupees five hundred per month " * 3)
    c = clean.shingles("income tax ordinance section one hundred and eleven applies")
    assert clean.jaccard(a, b) == 1.0
    assert clean.jaccard(a, c) == 0.0


def test_text_features():
    from ingest.features import FEATURES, text_features

    pages = ["SCHEDULE OF CHARGES\nCheque book fee Rs. 500 1,000\nplain words only here", ""]
    feats = text_features(pages, tokens=20)
    assert list(feats) == FEATURES
    assert feats["pages"] == 2
    assert feats["tokens_per_page"] == 10
    assert feats["table_line_share"] == 1 / 3
    assert feats["heading_line_share"] == 1 / 3
    assert feats["currency_mentions_per_page"] == 0.5


def test_ocr_header_variants_share_a_family():
    variants = [
        "PART I] THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025 {n}",
        "{n} THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025 [PART I",
        "PART J] THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025 {n}",
    ]
    bodies = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"]
    pages = [variants[i % 3].format(n=200 + i) + f"\nclause {w} applies"
             for i, w in enumerate(bodies)]
    pages.append("THE GAZETTE OF PAKISTAN, EXTRA., JUNE 29, 2025\nclause omega applies")
    boilerplate = clean.find_boilerplate(pages)
    for page in pages:
        text, removed = clean.strip_boilerplate(page, boilerplate)
        assert text.startswith("clause") and removed == 1


def test_ocr_word_validity():
    vocab = clean.build_vocabulary(["the income tax return shall be filed " * 2])
    good = "the income tax return shall be filed " * 4
    bad = "tne lncome tsx retum shali bc fiied qwx zzv " * 4
    assert clean.word_validity(good, vocab) == 1.0
    assert clean.word_validity(bad, vocab) < clean.OCR_MIN_VALID
    assert clean.word_validity("too short", vocab) is None
