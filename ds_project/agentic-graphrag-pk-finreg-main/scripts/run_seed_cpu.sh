#!/usr/bin/env bash
# M1 walking skeleton on CPU: every system answers the seed slice through Ollama (qwen2.5:1.5b),
# plus retrieval-only evidence recall for all systems. Needs `ollama serve` with qwen2.5:1.5b pulled.
#   bash scripts/run_seed_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
for s in A0 A1 A2 A3 A4 A5 A6; do
  if [ "$s" = "A6" ] && [ ! -f data/kg/kg_corrected.json ]; then echo "skip A6 (no kg_corrected.json)"; continue; fi
  $PY -m evaluation.evaluate --system $s --split seed --retrieval-only > /dev/null 2>&1 \
    && echo "$s retrieval-only: $($PY -c "import json;print(json.load(open('data/runs/${s}_seed_canned_retrieval/run.json'))['metrics']['evidence_recall'])")"
done
for s in A0 A4; do
  $PY -m evaluation.evaluate --system $s --split seed --llm ollama:qwen2.5:1.5b | tail -25
done
$PY scripts/cache_demo_answers.py data/runs/A4_seed_ollama-qwen2.5-1.5b
