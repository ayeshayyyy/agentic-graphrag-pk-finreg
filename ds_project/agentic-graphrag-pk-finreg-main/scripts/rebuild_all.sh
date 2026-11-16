#!/usr/bin/env bash
# Rebuild every derived artifact after a parser change, in dependency order.
#   bash scripts/rebuild_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
echo "[1/6] parse";        $PY -u -m ingest.parse > reports/parse_run.log 2>&1; tail -9 reports/parse_run.log
echo "[2/6] kg";           $PY -m kg.build --no-embed-merge > reports/kg_build.log 2>&1; head -20 reports/kg_build.log
echo "[3/6] index";        $PY -m retrieval.index build 2>&1 | grep -v Batches | tail -2
echo "[4/6] gold sample";  $PY scripts/make_gold_sample.py
echo "[5/6] metric check"; $PY scripts/check_parse.py metrics
echo "[6/6] bundle";       $PY scripts/make_gpu_bundle.py
