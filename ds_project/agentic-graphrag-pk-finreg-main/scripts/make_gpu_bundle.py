"""Pack code + derived data for the GPU notebooks into dist/pkfinreg_bundle.zip.

    python scripts/make_gpu_bundle.py

The zip contains document text (chunks), so upload it ONLY as a private Kaggle dataset
(e.g. "pkfinreg-bundle") or directly into a Colab session. Never make it public (FBR terms,
see docs/data_sources.md).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "src",
    "pyproject.toml",
    "data/processed/chunks.jsonl",
    "data/processed/metrics.jsonl",
    "data/processed/documents.csv",
    "data/kg",
    "data/index",
    "data/qa",
    "data/seed",
    "data/demo",
    "data/raw/manifest.csv",
    "app",
    "configs",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", "agentic_graphrag_pk_finreg.egg-info"}


def files():
    for inc in INCLUDE:
        p = ROOT / inc
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not (set(f.relative_to(ROOT).parts) & SKIP_PARTS) and f.suffix != ".partial":
                    yield f


def main() -> None:
    out = ROOT / "dist" / "pkfinreg_bundle.zip"
    out.parent.mkdir(exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=False).stdout.strip()
    except OSError:
        commit = ""
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": commit, "files": {}}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files():
            rel = f.relative_to(ROOT).as_posix()
            z.write(f, rel)
            manifest["files"][rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB  {len(manifest['files'])} files  commit {commit}")


if __name__ == "__main__":
    main()
