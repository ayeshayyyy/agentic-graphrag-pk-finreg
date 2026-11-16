# GPU jobs (Colab or Kaggle T4)

Everything that runs a language model lives here. Everything else runs on CPU locally.

Each notebook saves its progress after every batch and skips finished items on rerun. If a
session dies, just run it again.

| Notebook | Issue | Needs | Produces | Put the output at |
|---|---|---|---|---|
| `00_t4_spike.ipynb` | #20 | nothing | `t4_spike_results.json` | `docs/infra/t4_spike_results.json` |
| `01_kg_extraction.ipynb` | #24, #25 | bundle | `kg_extraction_out.zip` | unzip into `data/kg/` |

More notebooks are added below as the CPU work that feeds them lands.

## The bundle

Notebooks 01+ need `dist/pkfinreg_bundle.zip` (code + chunks + KG). Build it with
`python scripts/make_gpu_bundle.py`. **It contains document text: keep it private.**

- **Kaggle:** Datasets > New dataset > upload the zip, visibility **Private**, name `pkfinreg-bundle`.
  In the notebook: Add Input > Your datasets > pkfinreg-bundle. When the bundle changes, upload a new
  version of the same dataset.
- **Colab:** drag the zip into the file panel (`/content`), or put it anywhere in Google Drive.
  Colab notebooks mount Drive and write outputs to `MyDrive/pkfinreg_out`, so a disconnect loses nothing.

## Resuming a killed session

Just rerun all cells. Finished items are skipped.
- Colab: outputs live on Drive already.
- Kaggle: Save Version (Quick Save) before the session ends, then in the new session add that
  notebook's output as an input; the setup cell copies the partial files back.

## General setup

- **Colab:** Runtime > Change runtime type > T4 GPU. Upload files with the folder icon on the left.
- **Kaggle:** Create > New notebook > File > Import notebook. Settings: Accelerator GPU T4 x1,
  Internet on. Add the input dataset via "Add Input".
- Outputs: Colab writes to `/content`, Kaggle to `/kaggle/working` (Output tab).
