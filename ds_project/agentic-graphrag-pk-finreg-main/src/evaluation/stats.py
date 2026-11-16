"""Significance tests and error analysis over RunRecords (issue #45). CPU only.

    python -m evaluation.stats --a data/runs/A0_dev_... --b data/runs/A4_dev_... [--metric kf_all]
    python -m evaluation.stats --table data/runs/*_test_*      # results table for the paper

* Paired bootstrap (10,000 resamples) 95% CI of the per-item difference B - A.
* McNemar's exact test on the binary metric (kf_all): discordant pairs only.
* Failure modes per item: retrieval_miss (evidence not in context), abstained_wrongly,
  unsupported_citation, wrong_value (evidence present, facts missing), hallucinated_on_unanswerable.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

from jsonl_io import read_jsonl


def load_scores(run_dir: Path) -> dict[str, dict]:
    return {r["qa_id"]: r for r in read_jsonl(run_dir / "scores.jsonl")}


def paired_bootstrap(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    k = len(diffs)
    if k == 0:
        return {"n": 0}
    mean = sum(diffs) / k
    boots = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo, hi = boots[int(0.025 * n)], boots[int(0.975 * n) - 1]
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / n
    return {"n": k, "mean_diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_two_sided": round(min(1.0, p), 4)}


def mcnemar_exact(a: list[float], b: list[float]) -> dict:
    b_only = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    a_only = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only, "p_value": round(min(1.0, 2 * p), 6)}


def failure_mode(s: dict) -> str:
    if not s["answerable"]:
        return "ok" if s["abstained"] else "hallucinated_on_unanswerable"
    if s.get("kf_all") == 1.0:
        return "ok"
    if s["abstained"]:
        return "abstained_wrongly" if (s.get("evidence_recall") or 0) > 0 else "retrieval_miss_abstained"
    if (s.get("evidence_recall") or 0) == 0:
        return "retrieval_miss"
    if s.get("citation_valid") == 0.0:
        return "unsupported_citation"
    return "wrong_or_partial_value"


def compare(a_dir: Path, b_dir: Path, metric: str = "kf_all") -> dict:
    A, B = load_scores(a_dir), load_scores(b_dir)
    ids = sorted(set(A) & set(B))
    ans = [i for i in ids if A[i]["answerable"]]
    a = [A[i].get(metric) or 0.0 for i in ans]
    b = [B[i].get(metric) or 0.0 for i in ans]
    out = {"a": a_dir.name, "b": b_dir.name, "metric": metric, "items": len(ans),
           "a_mean": round(sum(a) / len(a), 4) if a else None, "b_mean": round(sum(b) / len(b), 4) if b else None,
           "bootstrap": paired_bootstrap(a, b), "mcnemar": mcnemar_exact(a, b) if metric == "kf_all" else None}
    for name, S in (("a", A), ("b", B)):
        out[f"failures_{name}"] = dict(Counter(failure_mode(S[i]) for i in ids))
    by_type = {}
    for t in sorted({A[i]["type"] for i in ans}):
        sel = [i for i in ans if A[i]["type"] == t]
        by_type[t] = {"n": len(sel), "a": round(sum(A[i].get(metric) or 0 for i in sel) / len(sel), 4),
                      "b": round(sum(B[i].get(metric) or 0 for i in sel) / len(sel), 4)}
    out["by_type"] = by_type
    return out


def table(run_dirs: list[Path]) -> str:
    cols = ["key_fact_recall", "kf_all", "evidence_recall", "citation_support", "citation_valid",
            "abstain_rate_unanswerable", "latency_ms_p50"]
    lines = ["| run | n | " + " | ".join(cols) + " | faithfulness | halluc. |",
             "|---|---|" + "---|" * (len(cols) + 2)]
    for d in run_dirs:
        rr = json.loads((d / "run.json").read_text(encoding="utf-8"))
        m = rr["metrics"]
        j = json.loads((d / "judge_summary.json").read_text()) if (d / "judge_summary.json").exists() else {}
        vals = [str(m.get(c, "")) for c in cols]
        lines.append(f"| {rr['run_id']} | {rr['n_items']} | " + " | ".join(vals)
                     + f" | {j.get('faithfulness', '')} | {j.get('hallucination_rate', '')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path)
    ap.add_argument("--b", type=Path)
    ap.add_argument("--metric", default="kf_all")
    ap.add_argument("--table", type=Path, nargs="*")
    args = ap.parse_args(argv)
    if args.table:
        print(table(args.table))
    if args.a and args.b:
        print(json.dumps(compare(args.a, args.b, args.metric), indent=2))


if __name__ == "__main__":
    main()
