# Infrastructure (issue #20)

Filled in from `docs/infra/t4_spike_results.json` once `gpu/00_t4_spike.ipynb` has run.

## Plan

- Free T4 (16 GB, compute 7.5, **no bf16**) on Colab or Kaggle. 4-bit NF4 weights, fp16 compute.
- Generator Qwen2.5-1.5B-Instruct; 3B for the A7 ablation and (likely) KG extraction.
- Constrained JSON: Outlines (`outlines.from_transformers`), with a prompt + parse + pydantic-validate
  fallback and one repair retry (`src/llm/backends.py`). Extraction batches 8 prompts per forward
  pass and only falls back to constrained decoding for items whose JSON doesn't parse.
- Judge: Granite 3.1 8B 4-bit (~5.5 GB), a different family from the generator.
- Embeddings (bge-small) and FAISS run on CPU; the corpus is ~6.4k child chunks.
- Everything resumable; outputs on Drive (Colab) or notebook output (Kaggle).

## Measured (fill from the spike)

| | Qwen2.5-1.5B | Qwen2.5-3B | Granite 3.1 8B |
|---|---|---|---|
| load time (s) | | | |
| VRAM after load (GB) | | | |
| tok/s, batch 1 | | | |
| tok/s, batch 8 | | | |
| JSON valid, prompt only (of 4) | | | — |
| JSON valid, Outlines (of 4) | | | — |

Library versions: (from `versions` in the results file)

## Quotas

| Platform | GPU hours | Max session | Notes |
|---|---|---|---|
| Kaggle | | | |
| Colab free | | | |

## Licences

- Qwen2.5-1.5B-Instruct: Apache-2.0.
- Qwen2.5-3B-Instruct: Qwen Research licence (research / non-commercial use). Fine for this project; state it in the paper.
- Llama 3.2 is gated (needs a Meta licence acceptance + HF token); not used.
- Granite 3.1 8B Instruct: Apache-2.0. bge-small-en-v1.5: MIT. nli-deberta-v3-base: Apache-2.0.
