# Agentic GraphRAG for Pakistani Financial Regulations

Multi-hop QA and compliance analysis over SBP, SECP and FBR regulations, built for free T4 GPUs with 1-3B open models. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
pytest
```

## Collecting documents

```
python -m ingest.scrape --source all --dry-run   # list what would be fetched
python -m ingest.scrape --source all             # FBR, HBL, Meezan
python -m ingest.scrape --manual-import          # SBP, SECP: see docs/manual_download.md
python -m ingest.scrape --verify                 # re-check every file against the manifest
```

Reruns skip finished files. See [docs/data_sources.md](docs/data_sources.md) for what each site allows.

Raw PDFs are not in git. The record of every document is `data/raw/manifest.csv`.

## Working on the project

Pick an issue, branch as `ws-a/12-short-name`, and open a PR that says `Closes #12`. CI must pass before merging.
