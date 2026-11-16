# Infrastructure (issue #20)

Measured with `gpu/00_t4_spike.ipynb` on **Colab, Tesla T4 (15.6 GB)**, 2026-11-16. Raw results:
[`docs/infra/t4_spike_results.json`](infra/t4_spike_results.json).

## Setup

- Free T4 on Colab or Kaggle. Weights in 4-bit NF4 (bitsandbytes, double quantisation), **fp16 compute**.
  torch reports `bf16_supported: true` on the T4, but the T4 has no native bf16 tensor cores (it is emulated and
  slow), so fp16 stays.
- Generator Qwen2.5-1.5B-Instruct; Qwen2.5-3B-Instruct for the A7 ablation and as the extraction candidate.
- Constrained JSON with Outlines (`outlines.from_transformers`, API confirmed working), with the prompt + parse +
  pydantic-validate fallback in `src/llm/backends.py`.
- Embeddings (bge-small) and FAISS on CPU. All jobs resumable.

## Measured

| | Qwen2.5-1.5B | Qwen2.5-3B | Granite 3.1 8B (judge) |
|---|---:|---:|---|
| load time (s, incl. download) | 84.5 | 249.7 | **not measured** (run ended before it) |
| VRAM after load (GB) | 1.16 | 2.06 | — |
| peak VRAM (GB) | 1.54 | 2.33 | — |
| tok/s, batch 1 | 13.2 | 15.1 | — |
| tok/s, batch 8 (aggregate) | 114.4 | 101.4 | — |
| JSON valid, prompt only | 1/4 | 3/4 | — |
| JSON valid, Outlines | 4/4 | 4/4 | — |
| s/item, prompt only | 3.7 | 9.5 | — |
| s/item, Outlines | 13.6 | 13.1 | — |

Library versions (Colab image, Python 3.13.16): torch 2.14.1+cu130, transformers 4.57.6, accelerate 1.15.0,
bitsandbytes 0.50.2, outlines 1.3.3, pydantic 2.14.2. These are pinned in the GPU notebooks.

### What this means

- **Memory is not a constraint.** 1.5B and 3B use under 2.5 GB, so the 8B judge (~5.5 GB in 4-bit) should fit
  next to the embedder. It still needs its own measurement (rerun the spike's model cell with only Granite, or
  just run `gpu/03_judge.ipynb`, which records its own load).
- **Batching is the speed lever:** 8 prompts per forward pass give ~7-9x the tokens/s of batch 1.
- **Constrained decoding is needed:** without it the 1.5B model produced valid JSON for 1 of 4 items, the 3B for
  3 of 4. With Outlines both were 4/4 at ~13 s/item.
- **KG extraction time estimate (GPU job 2, 3,144 chunks):** the extractor runs batches of 8 without constraints
  and redoes only the items whose JSON fails, with Outlines. With the 3B (~75% valid unconstrained):
  ~6 s/chunk batched + 25% × 13 s ≈ 9 s/chunk → **~8 h**, i.e. 2-3 sessions. With the 1.5B (~25% valid) almost
  every item falls back, ~13 s/chunk → ~11 h. So the 3B is also the faster choice. The job is ordered Finance
  Acts → bank schedules → Ordinance → Rules, so stopping early loses only the Rules.
- Sample outputs show the expected quality issues the bake-off and the evidence check exist for: relations like
  `AMENDS` used for a fee, `GOVERNED_BY "tax law"` (too vague). The extraction prompt in `src/kg/llm_extract.py`
  uses a narrower schema (implicit subject, 5 relations) than the spike's free triples.

## Quotas

| Platform | GPU hours | Max session | Notes |
|---|---|---|---|
| Kaggle | 30 h / week (published limit) | 12 h | not measured in the spike |
| Colab free | not published (dynamic) | not measured | spike ran on Colab; quota cell was not filled in |

## Licences

- Qwen2.5-1.5B-Instruct: Apache-2.0.
- Qwen2.5-3B-Instruct: Qwen Research licence (research / non-commercial use). Fine for this project; state it in the paper.
- Llama 3.2 is gated (needs licence acceptance + HF token): not used.
- Granite 3.1 8B Instruct: Apache-2.0. bge-small-en-v1.5: MIT. nli-deberta-v3-base: Apache-2.0.
