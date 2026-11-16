"""Claim-level faithfulness judge (issue #43, resolves #66). GPU: gpu/03_judge.ipynb.

* Claims: answer sentences with citations stripped (abstentions have none).
* LLM judge: a 7-8B model from a different family than the Qwen generator
  (default ibm-granite/granite-3.1-8b-instruct, Apache-2.0, ungated), 4-bit, constrained JSON verdict.
* NLI cross-check: cross-encoder/nli-deberta-v3-base entailment probability of claim given the
  best context block. A claim counts as supported only when both agree (strict) — both raw signals
  are stored so the paper can report each and their agreement.
* Calibration: ``calibrate`` correlates judge scores with human 1-5 faithfulness ratings
  (data/eval/human_ratings.csv: qa_id, system, rater, faithfulness) — Spearman + agreement.

    python -m evaluation.judge --run data/runs/A4_dev_hf-... --llm hf:ibm-granite/granite-3.1-8b-instruct
    python -m evaluation.judge --calibrate data/eval/human_ratings.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from agents.answer import ABSTAIN, CITE_RE
from jsonl_io import read_csv, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
JUDGE_MODEL = "ibm-granite/granite-3.1-8b-instruct"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

JUDGE_SYSTEM = """You check whether a claim is supported by evidence from Pakistani regulations or bank schedules.
SUPPORTED: the evidence states the claim (numbers must match exactly).
NOT_SUPPORTED: the evidence contradicts the claim or does not state it.
Judge only from the evidence, not from your own knowledge. Reply in JSON."""


class Verdict(BaseModel):
    verdict: Literal["SUPPORTED", "NOT_SUPPORTED"]
    reason: str = ""


def claims_of(answer: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (claim text, cited ids)."""
    if answer.strip().startswith(ABSTAIN):
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", answer.strip())
    out = []
    for p in parts:
        cites = CITE_RE.findall(p)
        text = CITE_RE.sub("", p).strip(" .")
        if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
            out.append((text, cites))
    return out


class NLI:
    def __init__(self, model: str = NLI_MODEL, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.m = CrossEncoder(model, device=device)
        # label order of the deberta NLI cross-encoders: contradiction, entailment, neutral
        self.ent = 1

    def entail(self, premise: str, hypothesis: str) -> float:
        import numpy as np

        logits = self.m.predict([(premise[:2000], hypothesis)])
        p = np.exp(logits[0]) / np.exp(logits[0]).sum()
        return float(p[self.ent])


def judge_record(rec: dict, llm, nli: NLI | None) -> dict:
    blocks = {b["id"]: b["text"] for b in rec["context"]}
    rows = []
    for claim, cites in claims_of(rec["answer"]["text"]):
        ev_ids = [c for c in cites if c in blocks] or list(blocks)[:4]
        evidence = "\n\n".join(f"[{c}]\n{blocks[c][:1800]}" for c in ev_ids)
        v = llm.generate_json(JUDGE_SYSTEM, f"Evidence:\n{evidence}\n\nClaim: {claim}", Verdict, max_new_tokens=120)
        ent = None
        if nli is not None:
            ent = max((nli.entail(blocks[c], claim) for c in ev_ids), default=0.0)
        llm_ok = v is not None and v.verdict == "SUPPORTED"
        rows.append({"claim": claim, "cited": cites, "llm_verdict": v.verdict if v else None,
                     "llm_reason": v.reason[:200] if v else "", "nli_entail": ent,
                     "supported": llm_ok and (ent is None or ent >= 0.5)})
    n = len(rows)
    return {"qa_id": rec["qa_id"], "system": rec["system"], "abstained": rec["answer"]["abstained"],
            "n_claims": n, "claims": rows,
            "faithfulness": (sum(r["supported"] for r in rows) / n) if n else None,
            "llm_faithfulness": (sum(r["llm_verdict"] == "SUPPORTED" for r in rows) / n) if n else None,
            "nli_faithfulness": (sum((r["nli_entail"] or 0) >= 0.5 for r in rows) / n) if n and nli else None,
            "hallucinated": any(not r["supported"] for r in rows)}


def judge_run(run_dir: Path, llm, nli: NLI | None, out: Path | None = None) -> dict:
    out = out or run_dir / "judge.jsonl"
    done = set()
    if out.exists():
        done = {r["qa_id"] for r in read_jsonl(out)}
    recs = read_jsonl(run_dir / "answers.jsonl")
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(recs, 1):
            if r["qa_id"] in done:
                continue
            f.write(json.dumps(judge_record(r, llm, nli), ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(recs)}] judged {r['qa_id']}", flush=True)
    return summarize(out)


def summarize(path: Path) -> dict:
    rows = read_jsonl(path)
    scored = [r for r in rows if r["faithfulness"] is not None]

    def mean(k):
        v = [r[k] for r in scored if r.get(k) is not None]
        return round(sum(v) / len(v), 4) if v else None

    claims = [c for r in rows for c in r["claims"]]
    agree = [((c["llm_verdict"] == "SUPPORTED") == ((c["nli_entail"] or 0) >= 0.5)) for c in claims
             if c["nli_entail"] is not None and c["llm_verdict"]]
    return {"answers": len(rows), "answers_with_claims": len(scored), "claims": len(claims),
            "faithfulness": mean("faithfulness"), "llm_faithfulness": mean("llm_faithfulness"),
            "nli_faithfulness": mean("nli_faithfulness"),
            "hallucination_rate": round(sum(r["hallucinated"] for r in scored) / len(scored), 4) if scored else None,
            "llm_nli_agreement": round(sum(agree) / len(agree), 4) if agree else None}


def calibrate(ratings_csv: Path, runs_root: Path = ROOT / "data" / "runs") -> dict:
    """Spearman correlation between judge faithfulness and mean human faithfulness rating (1-5)."""
    from collections import defaultdict

    from scipy.stats import spearmanr

    human = defaultdict(list)
    for r in read_csv(ratings_csv):
        human[(r["qa_id"], r["system"])].append(float(r["faithfulness"]))
    judged = {}
    for p in runs_root.glob("*/judge.jsonl"):
        for j in read_jsonl(p):
            if j["faithfulness"] is not None:
                judged[(j["qa_id"], j["system"])] = j["faithfulness"]
    keys = [k for k in human if k in judged]
    if len(keys) < 5:
        return {"pairs": len(keys), "note": "need at least 5 rated + judged answers"}
    h = [sum(human[k]) / len(human[k]) for k in keys]
    j = [judged[k] for k in keys]
    rho, p = spearmanr(h, j)
    # binary agreement: human >= 4 means faithful
    agree = sum((hh >= 4) == (jj >= 0.999) for hh, jj in zip(h, j)) / len(keys)
    return {"pairs": len(keys), "spearman": round(float(rho), 4), "p_value": float(p), "binary_agreement": round(agree, 4)}


def main(argv: list[str] | None = None) -> None:
    from llm import get_llm

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append", help="run directory (repeatable)")
    ap.add_argument("--llm", default=f"hf:{JUDGE_MODEL}")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--calibrate", type=Path)
    args = ap.parse_args(argv)
    if args.calibrate:
        print(json.dumps(calibrate(args.calibrate), indent=2))
        return
    llm = get_llm(args.llm)
    nli = None if args.no_nli else NLI()
    for run in args.run or []:
        s = judge_run(run, llm, nli)
        (run / "judge_summary.json").write_text(json.dumps({**s, "judge": llm.name, "nli": None if args.no_nli else NLI_MODEL},
                                                           indent=2))
        print(run, json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
