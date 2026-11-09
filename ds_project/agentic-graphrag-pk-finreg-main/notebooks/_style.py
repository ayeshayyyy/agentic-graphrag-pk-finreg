"""Shared plotting style and paths for the Phase 1 notebooks."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # ingest.* uses repo-relative paths such as data/processed
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Validated reference palette (categorical slots in fixed order, never cycled).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REGULATOR_COLORS = {"BANK": SERIES[0], "FBR": SERIES[1], "SBP": SERIES[2], "SECP": SERIES[3]}
CLASS_COLORS = {"text": SERIES[0], "scanned": SERIES[1], "blank": "#a3a29c"}
SEQUENTIAL = "Blues"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"

mpl.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 10,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "legend.frameon": False,
})


def save(fig, name: str) -> Path:
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    return path


def load_documents() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "documents.csv", dtype={"year": "string"})


def load_triage() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "triage.csv")


def load_pages() -> pd.DataFrame:
    with (PROCESSED / "pages.jsonl").open(encoding="utf-8") as handle:
        return pd.DataFrame(json.loads(line) for line in handle)


def short_label(row) -> str:
    """Compact document label for axes: regulator + short title."""
    title = str(row["title"])
    for cut in (" Amended upto", " (", " - "):
        title = title.split(cut)[0]
    return f"{row['doc_id'][:12]} · {title[:38]}"


plt.close("all")
