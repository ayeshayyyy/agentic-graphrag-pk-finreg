"""Numeric per-document features derived from clean page text.

Used by the EDA and preprocessing notebooks, and later as metadata when choosing
parsers (#15) and table extraction (#16). The features describe document *shape*;
they are not model inputs over the text itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_NUMBER = re.compile(r"^[\d.,%/()-]*\d[\d.,%/()-]*$")

FEATURES = [
    "pages",
    "tokens",
    "tokens_per_page",
    "numeric_token_share",
    "table_line_share",
    "heading_line_share",
    "mean_line_words",
    "currency_mentions_per_page",
]


def _is_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return 3 <= len(letters) and len(line.split()) <= 12 and line.upper() == line


def text_features(page_texts: Iterable[str], tokens: int) -> dict[str, float]:
    page_texts = list(page_texts)
    words = numeric = lines = table_lines = headings = line_words = currency = 0
    for text in page_texts:
        currency += len(re.findall(r"\b(?:Rs\.?|PKR|USD|US\$)\s?\d", text))
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            lines += 1
            line_words += len(parts)
            words += len(parts)
            nums = sum(bool(_NUMBER.match(p)) for p in parts)
            numeric += nums
            if nums >= 2:
                table_lines += 1
            if _is_heading(line):
                headings += 1
    n_pages = max(1, len(page_texts))
    return {
        "pages": len(page_texts),
        "tokens": tokens,
        "tokens_per_page": tokens / n_pages,
        "numeric_token_share": numeric / words if words else 0.0,
        "table_line_share": table_lines / lines if lines else 0.0,
        "heading_line_share": headings / lines if lines else 0.0,
        "mean_line_words": line_words / lines if lines else 0.0,
        "currency_mentions_per_page": currency / n_pages,
    }
