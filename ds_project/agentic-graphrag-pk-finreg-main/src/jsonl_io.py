"""Small JSONL / CSV readers that close their files."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path


def iter_lines(path: str | Path) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in iter_lines(path)]


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
