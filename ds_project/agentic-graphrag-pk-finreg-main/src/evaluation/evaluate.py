"""Run a system over a QA split and write a RunRecord (issue #41).

    python -m evaluation.evaluate --system A4 --split dev --llm hf:Qwen/Qwen2.5-1.5B-Instruct   # GPU
    python -m evaluation.evaluate --system A0 --split seed --llm ollama:qwen2.5:1.5b            # CPU smoke
    python -m evaluation.evaluate --system A4 --split dev --retrieval-only                     # no LLM

Writes data/runs/<run_id>/answers.jsonl (private: contains context text) and
data/runs/<run_id>/run.json (the RunRecord, committed). Resumable: finished qa_ids are skipped.
The test split refuses to run unless --unlock-test is given (it stays locked until M4).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from contracts.models import QAItem, RunRecord
from jsonl_io import iter_lines

from .metrics import aggregate, score_item

ROOT = Path(__file__).resolve().parents[2]
QA_DIR = ROOT / "data" / "qa"
SEED_QA = ROOT / "data" / "seed" / "qa_seed.jsonl"
RUNS = Path(os.environ.get("PKFINREG_RUNS", ROOT / "data" / "runs"))


def load_split(split: str) -> list[QAItem]:
    path = SEED_QA if split == "seed" else QA_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (QA split '{split}' not written yet)")
    items = [QAItem.model_validate_json(line) for line in iter_lines(path)]
    return [q for q in items if q.split == split]


def git_commit() -> str:
    """Commit of the code that ran: git if available, else the GPU bundle's manifest (no .git in the bundle)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=False).stdout.strip()
    except OSError:
        sha = ""
    manifest = ROOT / "BUNDLE_MANIFEST.json"
    if not sha and manifest.exists():
        sha = "bundle:" + json.loads(manifest.read_text(encoding="utf-8")).get("git_commit", "")
    return sha


def context_blocks(ctx, store) -> list[dict]:
    out = []
    for cid, text in ctx.blocks:
        c = store.by_id.get(cid)
        out.append({"id": cid, "doc_id": c.doc_id if c else "", "pages": c.pages if c else [], "text": text})
    return out


def run_eval(system: str, split: str, llm_spec: str, run_id: str | None = None, retrieval_only: bool = False,
             limit: int | None = None, runner=None, llm=None, retriever=None, kg=None) -> RunRecord:
    from agents.flow import SYSTEMS, make_runner
    from llm import CannedLLM, get_llm

    if system == "A7" and "3B" not in (llm.name if llm else llm_spec):
        raise ValueError("A7 is the full system with the 3B generator: pass --llm hf:Qwen/Qwen2.5-3B-Instruct")
    items = load_split(split)[: limit or None]
    llm = CannedLLM() if retrieval_only else (llm or get_llm(llm_spec))
    runner = runner or make_runner(system, llm, retriever=retriever, kg=kg)
    run_id = run_id or f"{system}_{split}_{llm.name.replace('/', '-').replace(':', '-')}" + (
        "_retrieval" if retrieval_only else "")
    out_dir = RUNS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / "answers.jsonl"
    done = {}
    if ans_path.exists():
        for line in iter_lines(ans_path):
            r = json.loads(line)
            done[r["qa_id"]] = r
    with open(ans_path, "a", encoding="utf-8") as f:
        for i, q in enumerate(items, 1):
            if q.qa_id in done:
                continue
            t = time.time()
            if retrieval_only:
                state = runner.retrieve_only(q.question)
                ctx = state["context"]
                from contracts.models import Answer

                answer = Answer(text="", abstained=False, trace=state["trace"],
                                latency_ms=int((time.time() - t) * 1000))
            else:
                answer = runner.answer(q.question)
                ctx = runner.last_context
            rec = {"qa_id": q.qa_id, "system": system, "question": q.question,
                   "answer": answer.model_dump(), "context": context_blocks(ctx, runner.store)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[q.qa_id] = rec
            print(f"[{i}/{len(items)}] {q.qa_id} {answer.latency_ms} ms  abstained={answer.abstained}", flush=True)
    rows = [score_item(q.model_dump(), done[q.qa_id]) for q in items if q.qa_id in done]
    (out_dir / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    metrics = aggregate(rows)
    if retrieval_only:
        metrics = {k: v for k, v in metrics.items() if k in ("n", "n_answerable", "evidence_recall", "by_type",
                                                              "by_hops", "latency_ms_p50", "latency_ms_mean")}
    cfg = SYSTEMS[system]
    rr = RunRecord(run_id=run_id, system=system, split=split, llm=llm.name, kg_path=cfg.kg_path.replace(str(ROOT), "."),
                   git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), n_items=len(rows),
                   config={**cfg.__dict__, "kg_path": cfg.kg_path.replace(str(ROOT), "."),
                           "retrieval_only": retrieval_only, "llm_stats": llm.stats},
                   metrics=metrics, answers_path=f"data/runs/{run_id}/answers.jsonl")
    (out_dir / "run.json").write_text(rr.model_dump_json(indent=2), encoding="utf-8")
    return rr


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"])
    ap.add_argument("--split", required=True, choices=["seed", "dev", "test"])
    ap.add_argument("--llm", default="canned")
    ap.add_argument("--run-id")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--unlock-test", action="store_true", help="only after the system is frozen (M4)")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("test split is locked until M4: pass --unlock-test once code, KG and prompts are tagged")
    rr = run_eval(args.system, args.split, args.llm, args.run_id, args.retrieval_only, args.limit)
    print(json.dumps(rr.metrics, indent=2))


if __name__ == "__main__":
    main()
