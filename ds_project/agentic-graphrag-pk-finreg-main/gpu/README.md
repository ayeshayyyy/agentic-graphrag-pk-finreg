# GPU jobs (Colab or Kaggle T4)

Everything that runs a language model lives here; everything else runs on CPU locally. Every notebook
saves after each item and skips finished items on rerun, so a killed session just means "run it again".

| # | Notebook | Issues | When | Needs | Time | Output -> put it at |
|---|---|---|---|---|---|---|
| 1 | `00_t4_spike.ipynb` | #20 | now | nothing | ~1 h | `t4_spike_results.json` -> `docs/infra/` |
| 2 | `01_kg_extraction.ipynb` | #24, #25 | now | bundle | 0.5 h bake-off + 2-4 h full | `kg_extraction_out.zip` -> unzip into `data/kg/` |
| 3 | `02_answers.ipynb` (`SPLIT="seed"`) | M1 | now | bundle | ~15 min | `answers_out.zip` -> unzip into `data/runs/` |
| 4 | `02_answers.ipynb` (`SPLIT="dev"`) | Stage 7 | after `data/qa/dev.jsonl` exists and the KG includes job 2 | new bundle | ~1 h per system | same |
| 5 | `03_judge.ipynb` | #43 | after any job 3/4/6 | bundle + runs | 1-3 h | `judge_out.zip` -> unzip into `data/runs/` |
| 6 | `02_answers.ipynb` (`SPLIT="test"`, A0-A7, `UNLOCK_TEST=True`) | #44 | M4 only, after the freeze tag | frozen bundle | 4-8 h | same |
| 7 | all of the above on a fresh T4 from the tagged commit | M4 repro | M4 | — | 2-4 h | compare with the RunRecords |
| 8 | `04_demo.ipynb` | #49 | presentation | bundle | live | share link |

Jobs 1, 2 and 3 can run in parallel (separate sessions / accounts). Job 3 on the seed split works with
the rule-only KG; rerun it after job 2 is merged to see the effect of the LLM facts.

## The bundle

Notebooks 01+ need `dist/pkfinreg_bundle.zip` (code + chunks + KG + index). Build it with
`python scripts/make_gpu_bundle.py` (or `bash scripts/rebuild_all.sh`, which rebuilds everything first).
**It contains document text: keep it private.**

- **Kaggle:** Datasets > New dataset > upload the zip, visibility **Private**, name `pkfinreg-bundle`.
  In the notebook: Add Input > Your datasets > pkfinreg-bundle. When the bundle changes, upload a
  **new version** of the same dataset.
- **Colab:** drag the zip into the file panel (`/content`), or put it anywhere in Google Drive.
  Colab notebooks mount Drive and write outputs to `MyDrive/pkfinreg_out`, so a disconnect loses nothing.

The bundle's `BUNDLE_MANIFEST.json` records the commit it was built from; RunRecords record it too.

## Resuming a killed session

Rerun all cells; finished items are skipped.
- Colab: outputs live on Drive already.
- Kaggle: Save Version (Quick Save) before the session ends, then in the new session add that
  notebook's output as an input; the setup cell copies the partial files back.

## Models

| Role | Model | Licence |
|---|---|---|
| Generator (system + baselines) | Qwen/Qwen2.5-1.5B-Instruct (A7: Qwen2.5-3B-Instruct) | Apache-2.0 (1.5B); Qwen Research licence (3B, non-commercial) |
| KG extraction | winner of the #25 bake-off (default Qwen2.5-3B-Instruct) | as above |
| Faithfulness judge | ibm-granite/granite-3.1-8b-instruct + cross-encoder/nli-deberta-v3-base | Apache-2.0 |
| Embedder | BAAI/bge-small-en-v1.5 (runs on CPU) | MIT |

All load in 4-bit NF4 with fp16 compute (the T4 has no bf16). No gated models, so no HF token is needed.
