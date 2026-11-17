"""Generate the GPU notebooks in gpu/ (except 00, see build_gpu_spike.py).

    python scripts/build_gpu_notebooks.py
"""

from nbgen import write_notebook

PIP = """
# versions measured working on a Colab T4 by gpu/00_t4_spike.ipynb (docs/infra.md).
# huggingface_hub is pinned because Kaggle's image ships hub 2.x, which transformers 4.57 refuses to import with.
# If transformers was already imported in this session, restart the kernel after this cell.
%pip install -q "transformers==4.57.6" "huggingface_hub>=0.34,<1.0""accelerate==1.15.0" "bitsandbytes==0.50.2" "outlines==1.3.3" "pydantic>=2.7" "sentence-transformers>=3" faiss-cpu rank_bm25 networkx langgraph
"""

SETUP = '''
# Finds the bundle (Kaggle input dataset, Colab upload, or Google Drive), unpacks it to WORK,
# and copies any outputs from an earlier session into OUT so the jobs resume.
import glob, os, shutil, sys, zipfile, json
ON_KAGGLE = os.path.exists("/kaggle/working")
BASE = "/kaggle/working" if ON_KAGGLE else "/content"
USE_DRIVE = not ON_KAGGLE        # Colab: keep outputs on Drive so a disconnect loses nothing
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/pkfinreg_out" if USE_DRIVE else f"{BASE}/out"
os.makedirs(OUT, exist_ok=True)
WORK = f"{BASE}/work"

def find_bundle():
    for m in glob.glob("/kaggle/input/**/BUNDLE_MANIFEST.json", recursive=True):
        return ("dir", os.path.dirname(m))          # Kaggle unzips uploaded zips
    for z in (glob.glob(f"{BASE}/pkfinreg_bundle*.zip") + glob.glob("/kaggle/input/**/pkfinreg_bundle*.zip", recursive=True)
              + glob.glob("/content/drive/MyDrive/**/pkfinreg_bundle*.zip", recursive=True)):
        return ("zip", z)
    raise FileNotFoundError("pkfinreg_bundle.zip not found: upload it to /content (Colab) or add the private "
                            "Kaggle dataset as input")

kind, src = find_bundle()
if os.path.exists(WORK):
    shutil.rmtree(WORK)
if kind == "zip":
    zipfile.ZipFile(src).extractall(WORK)
else:
    shutil.copytree(src, WORK)
os.chdir(WORK)
sys.path.insert(0, f"{WORK}/src")
print("bundle:", src, json.load(open("BUNDLE_MANIFEST.json"))["created"])

# resume: bring back outputs saved by an earlier session (Kaggle: add the old notebook output as input)
for f in glob.glob("/kaggle/input/**/*.jsonl", recursive=True) + glob.glob("/kaggle/input/**/*.json", recursive=True):
    name = os.path.basename(f)
    if name.startswith(("llm_extractions", "bakeoff_", "answers_", "judge_")) and not os.path.exists(f"{OUT}/{name}"):
        shutil.copy(f, f"{OUT}/{name}")
print("OUT:", OUT, sorted(os.listdir(OUT)))
'''

ZIP_OUT = '''
import shutil
archive = shutil.make_archive(f"{BASE}/{NAME}", "zip", OUT)
print("Download:", archive)
'''

NB01 = [
    ("md", """
# 01 - KG extraction with a local LLM (issues #24, #25)

**Run on:** Colab T4 or Kaggle T4 (Internet on). **Input:** `pkfinreg_bundle.zip` (private).
**Output:** `kg_extraction_out.zip` with `llm_extractions.jsonl`, `bakeoff_*.jsonl`, `bakeoff_summary.json`.
Unzip it into the repo at `data/kg/`.

Two parts:
1. **Bake-off** (~30-40 min): Qwen2.5-1.5B vs 3B, zero-shot vs 3-shot, on the 30 gold-sample chunks.
2. **Full extraction** (~2-4 h, resumable): the chosen model over ~3,100 chunks. If the session dies,
   just run the notebook again: finished chunks are skipped (Colab saves to Drive; on Kaggle, add the
   previous version's output as an input).
"""),
    ("code", "!nvidia-smi"),
    ("code", PIP),
    ("code", SETUP),
    ("code", """
RUN_BAKEOFF = True
RUN_FULL = True
BAKEOFF_MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
FULL_MODEL = "Qwen/Qwen2.5-3B-Instruct"   # change after the bake-off if 1.5B is as good
FULL_SHOTS = 3
BATCH = 8                                  # lower to 4 if you hit CUDA out-of-memory
"""),
    ("code", """
import gc, json, time, torch
from pathlib import Path
from contracts.models import Chunk
from kg.llm_extract import run, select_chunks, priority
from llm import HFLLM

chunks = [Chunk.model_validate_json(l) for l in open("data/processed/chunks.jsonl", encoding="utf-8")]
by_id = {c.chunk_id: c for c in chunks}
sample = [by_id[json.loads(l)["chunk_id"]] for l in open("data/kg/gold_template.jsonl", encoding="utf-8")]
kg = json.load(open("data/kg/kg.json", encoding="utf-8"))
superseded = {n["properties"]["doc_id"] for n in kg["nodes"] if n["type"] == "Regulation" and n["properties"].get("status") == "superseded"}
full = sorted((c for c in select_chunks(chunks) if c.doc_id not in superseded), key=priority)
print(len(sample), "bake-off chunks;", len(full), "chunks for full extraction")

def free(llm):
    del llm.model
    gc.collect(); torch.cuda.empty_cache()
"""),
    ("code", """
if RUN_BAKEOFF:
    summary = {}
    for model_id in BAKEOFF_MODELS:
        llm = HFLLM(model_id)
        for shots in (0, 3):
            tag = f"{model_id.split('/')[-1]}_{shots}shot"
            path = Path(OUT) / f"bakeoff_{tag}.jsonl"
            t = time.time()
            run(llm, sample, path, shots=shots, batch=BATCH)
            recs = [json.loads(l) for l in open(path)]
            summary[tag] = {
                "json_ok": sum(r["json_ok"] for r in recs) / len(recs),
                "facts_per_chunk": sum(len(r["facts"]) for r in recs) / len(recs),
                "evidence_drop_rate": sum(r["dropped_no_evidence"] for r in recs) / max(1, sum(r["dropped_no_evidence"] + len(r["facts"]) for r in recs)),
                "sec_per_chunk": round(sum(r["seconds"] for r in recs) / len(recs), 2),
            }
            print(tag, summary[tag])
        free(llm)
    json.dump(summary, open(f"{OUT}/bakeoff_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
"""),
    ("code", """
if RUN_FULL:
    llm = HFLLM(FULL_MODEL)
    run(llm, full, Path(OUT) / "llm_extractions.jsonl", shots=FULL_SHOTS, batch=BATCH)
    print(llm.stats)
"""),
    ("code", "NAME = 'kg_extraction_out'\n" + ZIP_OUT),
]

NB02 = [
    ("md", """
# 02 - Answer generation: graph system, baselines, ablations (issues #34, #35, #44)

**Run on:** Colab/Kaggle T4. **Input:** latest `pkfinreg_bundle.zip`. **Output:** `answers_out.zip`
(one folder per run under `runs/`, each with `answers.jsonl` and `run.json`, the RunRecord).
Unzip into the repo at `data/runs/`.

Set `SPLIT` and `SYSTEMS` in the config cell:
- **Now:** `SPLIT = "seed"` (20 items, ~10 min): the end-to-end smoke test (M1).
- **Stage 7:** `SPLIT = "dev"`, systems A0, A1, A4 (+ A2, A3, A5 for error analysis).
- **Stage 8 only (after the freeze):** `SPLIT = "test"`, all of A0-A7, `UNLOCK_TEST = True`.

Resumable: rerun after a disconnect and finished questions are skipped.
"""),
    ("code", "!nvidia-smi"),
    ("code", PIP),
    ("code", SETUP),
    ("code", """
SPLIT = "seed"
SYSTEMS = ["A0", "A1", "A4"]          # A7 needs GEN_MODEL = 3B
GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
UNLOCK_TEST = False
os.environ["PKFINREG_RUNS"] = f"{OUT}/runs"
"""),
    ("code", """
import json
from evaluation.evaluate import run_eval
from llm import HFLLM
from retrieval.index import Retriever
from kg.graph import KG

assert SPLIT != "test" or UNLOCK_TEST, "test split is locked until M4"
llm = HFLLM(GEN_MODEL)
retriever = Retriever.load()
kg = KG.load()
results = {}
for system in SYSTEMS:
    kg_for = KG.load(Path("data/kg/kg_corrected.json")) if system == "A6" else kg
    rr = run_eval(system, SPLIT, f"hf:{GEN_MODEL}", llm=llm, retriever=retriever, kg=kg_for)
    results[system] = rr.metrics
    print(system, json.dumps({k: v for k, v in rr.metrics.items() if not k.startswith("by_")}, indent=1))
json.dump(results, open(f"{OUT}/summary_{SPLIT}.json", "w"), indent=2)
""".replace("from kg.graph import KG", "from pathlib import Path\nfrom kg.graph import KG")),
    ("code", "NAME = 'answers_out'\n" + ZIP_OUT),
]

NB03 = [
    ("md", """
# 03 - Faithfulness judge (issue #43)

**Run on:** T4 (the 8B judge in 4-bit needs ~6 GB). **Input:** latest bundle + the `runs/` folder from
notebook 02 (Colab: it's already in `MyDrive/pkfinreg_out/runs`; Kaggle: add notebook 02's output as input).
**Output:** `judge_out.zip` with `judge.jsonl` + `judge_summary.json` per run. Unzip into `data/runs/`.

Judge: IBM Granite 3.1 8B (a different model family from the Qwen generator) plus an NLI cross-check.
"""),
    ("code", "!nvidia-smi"),
    ("code", PIP),
    ("code", SETUP + '''
# bring runs from notebook 02 into OUT/runs
for f in glob.glob("/kaggle/input/**/runs/*/answers.jsonl", recursive=True):
    d = os.path.basename(os.path.dirname(f))
    os.makedirs(f"{OUT}/runs/{d}", exist_ok=True)
    for g in glob.glob(os.path.dirname(f) + "/*"):
        if not os.path.exists(f"{OUT}/runs/{d}/{os.path.basename(g)}"):
            shutil.copy(g, f"{OUT}/runs/{d}/")
'''),
    ("code", """
JUDGE_MODEL = "ibm-granite/granite-3.1-8b-instruct"
ONLY = []            # run ids to judge; empty = every run without a judge_summary.json
"""),
    ("code", """
import json
from pathlib import Path
from evaluation.judge import NLI, judge_run, NLI_MODEL
from llm import HFLLM

runs = sorted(p for p in Path(f"{OUT}/runs").glob("*") if (p / "answers.jsonl").exists())
if ONLY:
    runs = [p for p in runs if p.name in ONLY]
else:
    runs = [p for p in runs if not (p / "judge_summary.json").exists()]
print([p.name for p in runs])
llm = HFLLM(JUDGE_MODEL)
nli = NLI(device="cuda")
for run in runs:
    s = judge_run(run, llm, nli)
    (run / "judge_summary.json").write_text(json.dumps({**s, "judge": llm.name, "nli": NLI_MODEL}, indent=2))
    print(run.name, s)
"""),
    ("code", "NAME = 'judge_out'\n" + ZIP_OUT),
]

NB04 = [
    ("md", """
# 04 - Live demo on a T4 (issue #49)

Starts the Gradio app with the full system (A4) and prints a public share link (valid ~72 h).
Keep the cached mode (`python app/app.py --cached`, no GPU) as the fallback for the presentation.
"""),
    ("code", "!nvidia-smi"),
    ("code", PIP + '%pip install -q gradio pyvis'),
    ("code", SETUP),
    ("code", """
import subprocess, sys
GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
!cd {WORK} && {sys.executable} app/app.py --llm hf:{GEN_MODEL} --share
"""),
]

if __name__ == "__main__":
    for name, cells in (("01_kg_extraction", NB01), ("02_answers", NB02), ("03_judge", NB03), ("04_demo", NB04)):
        write_notebook(f"gpu/{name}.ipynb", cells)
        print(f"wrote gpu/{name}.ipynb")
