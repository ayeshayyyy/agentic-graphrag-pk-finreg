"""Generate gpu/00_t4_spike.ipynb (issue #20). Standalone: needs no repo code or data."""

from nbgen import write_notebook

CELLS = [
    ("md", """
# 00 - T4 infrastructure spike (issue #20)

Standalone notebook: needs no repo code and no data.

**Run on:** Colab (Runtime > Change runtime type > T4 GPU) or Kaggle (Settings > Accelerator > GPU T4 x1, Internet on).

**Output:** `t4_spike_results.json`. Download it and put it in the repo at `docs/infra/t4_spike_results.json`.

Run all cells top to bottom (~40-60 min, mostly model downloads). If a model fails, the notebook records the error and keeps going.
"""),
    ("code", """
!nvidia-smi
"""),
    ("code", """
%pip install -q "transformers>=4.46,<5" "accelerate>=1.0" "bitsandbytes>=0.44" "outlines>=1.0" "pydantic>=2.7"
"""),
    ("code", """
import gc, json, os, platform, re, sys, time, traceback
from importlib.metadata import version, PackageNotFoundError
import torch

ON_KAGGLE = os.path.exists("/kaggle/working")
OUT_DIR = "/kaggle/working" if ON_KAGGLE else "/content"
OUT = os.path.join(OUT_DIR, "t4_spike_results.json")

def v(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None

results = {
    "platform": "kaggle" if ON_KAGGLE else "colab",
    "python": sys.version.split()[0],
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None,
    "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
    "versions": {p: v(p) for p in ["torch", "transformers", "accelerate", "bitsandbytes", "outlines", "pydantic"]},
    "models": {},
}
def save():
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
save()
print(json.dumps(results, indent=2))
"""),
    ("code", """
from pydantic import BaseModel, Field
from typing import Literal
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

class Triple(BaseModel):
    subject: str
    relation: Literal["REQUIRES_DOC", "CONDITIONED_ON", "GOVERNED_BY", "APPLIES_TO", "EXCEPTED_IF", "LIMIT_SET_TO", "AMENDS", "SUPERSEDES"]
    object: str
    evidence: str

class Extraction(BaseModel):
    triples: list[Triple] = Field(max_length=8)

SAMPLES = [
    "149. Salary.-(1) Every employer paying salary to an employee shall, at the time of payment, deduct tax from the amount paid at the employee's average rate of tax computed at the rates specified in Division I of Part I of the First Schedule.",
    "Account opening: The customer shall provide a copy of a valid CNIC and proof of income. Accounts for non-resident Pakistanis require a NICOP. Minimum balance requirement Rs. 25,000; fee for falling below minimum balance Rs. 150 per month.",
    "(2) In the Income Tax Ordinance, 2001, in section 7B, for the words 'fifteen per cent' the words 'twenty per cent' shall be substituted, with effect from the first day of July, 2025.",
    "Cash withdrawal from ATM of other banks: Rs. 35 per transaction plus FED. Inter-bank funds transfer via RAAST: Free. Cheque book issuance (25 leaves): Rs. 300.",
]
SYSTEM = ("You extract knowledge-graph triples from Pakistani financial regulation text. "
          "Return JSON only, matching the schema {\\"triples\\": [{\\"subject\\", \\"relation\\", \\"object\\", \\"evidence\\"}]}. "
          "Allowed relations: REQUIRES_DOC, CONDITIONED_ON, GOVERNED_BY, APPLIES_TO, EXCEPTED_IF, LIMIT_SET_TO, AMENDS, SUPERSEDES. "
          "evidence must be an exact substring of the text.")

def prompt_for(tok, text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Text:\\n" + text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def parse_json(s):
    m = re.search(r"\\{.*\\}", s, re.S)
    if not m:
        return None
    try:
        return Extraction.model_validate_json(m.group(0))
    except Exception:
        return None

def load_4bit(model_id):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto",
                                                 torch_dtype=torch.float16)
    return tok, model

def throughput(tok, model, batch=1, new_tokens=200):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = [prompt_for(tok, SAMPLES[i % len(SAMPLES)]) for i in range(batch)]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    torch.cuda.synchronize(); t = time.time()
    out = model.generate(**enc, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize(); dt = time.time() - t
    gen = (out.shape[1] - enc["input_ids"].shape[1]) * batch
    return round(gen / dt, 1)

def json_unconstrained(tok, model):
    ok, t = 0, time.time()
    for s in SAMPLES:
        enc = tok(prompt_for(tok, s), return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        txt = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ok += parse_json(txt) is not None
    return {"valid": ok, "of": len(SAMPLES), "sec_per_item": round((time.time() - t) / len(SAMPLES), 2)}

def json_outlines(tok, model):
    import outlines
    ok, t, api = 0, time.time(), None
    try:
        om = outlines.from_transformers(model, tok); api = "outlines>=1.0 from_transformers"
        gen = lambda p: om(p, Extraction, max_new_tokens=400)
    except AttributeError:
        om = outlines.models.Transformers(model, tok); api = "outlines 0.x generate.json"
        g = outlines.generate.json(om, Extraction)
        gen = lambda p: g(p, max_tokens=400)
    samples_out = []
    for s in SAMPLES:
        r = gen(prompt_for(tok, s))
        r = r if isinstance(r, str) else r.model_dump_json()
        samples_out.append(r[:400])
        try:
            Extraction.model_validate_json(r); ok += 1
        except Exception:
            pass
    return {"api": api, "valid": ok, "of": len(SAMPLES),
            "sec_per_item": round((time.time() - t) / len(SAMPLES), 2), "sample_output": samples_out[:2]}
"""),
    ("code", """
MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "generator", True),
    ("Qwen/Qwen2.5-3B-Instruct", "generator", True),
    ("ibm-granite/granite-3.1-8b-instruct", "judge", False),   # different family from the generator, Apache-2.0, not gated
]

for model_id, role, test_json in MODELS:
    r = {"role": role}
    results["models"][model_id] = r
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t = time.time()
        tok, model = load_4bit(model_id)
        r["load_sec"] = round(time.time() - t, 1)
        r["vram_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        r["tok_per_sec_batch1"] = throughput(tok, model, 1)
        r["tok_per_sec_batch8"] = throughput(tok, model, 8)
        r["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if test_json:
            r["json_prompt_only"] = json_unconstrained(tok, model)
            try:
                r["json_outlines"] = json_outlines(tok, model)
            except Exception as e:
                r["json_outlines"] = {"error": repr(e)[:500]}
        r["ok"] = True
    except Exception as e:
        r["ok"] = False
        r["error"] = traceback.format_exc()[-1500:]
    finally:
        print(model_id, json.dumps(r, indent=2)[:2000])
        save()
        for name in ("model", "tok"):
            globals().pop(name, None)
        gc.collect(); torch.cuda.empty_cache()
"""),
    ("md", """
## Fill in by hand, then run the last cell

Check these on the platform's UI and type them in below:
- **Colab:** Runtime > Disconnect and delete runtime shows nothing useful; note how long a free T4 session lasted before disconnection if you know it, and whether you were refused a GPU.
- **Kaggle:** Settings shows the weekly GPU quota (normally 30 h/week) and the hours used.
"""),
    ("code", """
results["quota_notes"] = {
    "weekly_gpu_hours": "",        # e.g. "30 (Kaggle)" or "unknown (Colab, dynamic)"
    "max_session_hours": "",       # e.g. "12 (Kaggle), ~4 observed on Colab"
    "notes": "",
}
save()
print(open(OUT).read())
print("\\nDownload:", OUT)
"""),
]

if __name__ == "__main__":
    write_notebook("gpu/00_t4_spike.ipynb", CELLS)
    print("wrote gpu/00_t4_spike.ipynb")
