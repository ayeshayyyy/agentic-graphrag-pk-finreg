"""Generate evaluation figures, abstention confusion matrices, and CSV summary for A0-A5 test runs."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.stats import failure_mode
from jsonl_io import read_jsonl

SYSTEMS = ["A0", "A1", "A2", "A3", "A4", "A5"]
SYS_LABELS = {
    "A0": "A0\n(Dense)",
    "A1": "A1\n(Hybrid)",
    "A2": "A2\n(Graph only)",
    "A3": "A3\n(No metrics)",
    "A4": "A4\n(Full routed)",
    "A5": "A5\n(No routing)",
}
QTYPES = [
    "amendment",
    "fee_lookup",
    "provision_lookup",
    "cross_document",
    "temporal_comparison",
    "exception",
    "definition",
    "required_documents",
]
FAIL_ORDER = [
    "ok",
    "wrong_or_partial_value",
    "unsupported_citation",
    "retrieval_miss",
    "retrieval_miss_abstained",
    "abstained_wrongly",
    "hallucinated_on_unanswerable",
]
FAIL_COLORS = {
    "ok": "#2ca02c",
    "wrong_or_partial_value": "#ff7f0e",
    "unsupported_citation": "#9467bd",
    "retrieval_miss": "#d62728",
    "retrieval_miss_abstained": "#8c564b",
    "abstained_wrongly": "#e377c2",
    "hallucinated_on_unanswerable": "#1f1f1f",
}


def load_runs() -> dict[str, dict]:
    runs = {}
    for s in SYSTEMS:
        d = ROOT / "data" / "runs" / f"{s}_test_hf-Qwen-Qwen2.5-1.5B-Instruct"
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        scores = read_jsonl(d / "scores.jsonl")
        runs[s] = {"metrics": run["metrics"], "scores": scores}
    return runs


def confusion_counts(scores: list[dict]) -> dict[str, float]:
    # Positive class = Unanswerable (should abstain)
    tp = sum(1 for r in scores if not r["answerable"] and r["abstained"])
    fn = sum(1 for r in scores if not r["answerable"] and not r["abstained"])
    fp = sum(1 for r in scores if r["answerable"] and r["abstained"])
    tn = sum(1 for r in scores if r["answerable"] and not r["abstained"])
    total = tp + fn + fp + tn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "acc": acc, "prec": prec, "rec": rec, "f1": f1}


def plot_overall(runs: dict[str, dict], out: Path) -> None:
    metrics = [
        ("kf_all", "Strict Accuracy (kf_all)"),
        ("key_fact_recall", "Key-Fact Recall"),
        ("evidence_recall", "Evidence Recall"),
        ("citation_support", "Citation Support"),
        ("citation_valid", "Citation Valid"),
    ]
    x = np.arange(len(SYSTEMS))
    w = 0.15
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    for i, (k, label) in enumerate(metrics):
        vals = [runs[s]["metrics"].get(k, 0.0) for s in SYSTEMS]
        bars = ax.bar(x + (i - 2) * w, vals, w, label=label)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([SYS_LABELS[s] for s in SYSTEMS])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score")
    ax.set_title("Test Set Performance Across Systems A0–A5 (n = 295, Qwen2.5-1.5B-Instruct)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "eval_overall_metrics.png")
    plt.close(fig)


def plot_confusion(runs: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), dpi=160)
    for ax, s in zip(axes.flat, SYSTEMS):
        c = confusion_counts(runs[s]["scores"])
        # Rows: True [Answerable, Unanswerable]; Cols: Pred [Answered, Abstained]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=265)
        for (r, col), val in np.ndenumerate(mat):
            color = "white" if val > 140 else "black"
            ax.text(col, r, str(val), ha="center", va="center", fontsize=12, fontweight="bold", color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Answered", "Abstained"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Answerable", "Unanswerable"], fontsize=9)
        ax.set_title(
            f"{s}: Acc={c['acc']:.3f} | Unans F1={c['f1']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
    fig.suptitle("Abstention Confusion Matrices on Test Set (A0–A5, n = 295)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "eval_abstention_confusion_matrices.png")
    plt.close(fig)


def plot_hops(runs: dict[str, dict], out: Path) -> None:
    hops = ["1", "2", "3"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160, sharex=True)
    for ax, metric, title in [
        (axes[0], "kf_all", "Strict Accuracy (kf_all) by Hop Count"),
        (axes[1], "evidence_recall", "Evidence Recall by Hop Count"),
    ]:
        for s in SYSTEMS:
            vals = [runs[s]["metrics"]["by_hops"][h][metric] for h in hops]
            ax.plot(hops, vals, marker="o", linewidth=2, label=s)
        ax.set_xlabel("Hop Count")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.set_ylim(0, 0.7)
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "eval_by_hops.png")
    plt.close(fig)


def plot_type_heatmap(runs: dict[str, dict], out: Path) -> None:
    mat = np.array([[runs[s]["metrics"]["by_type"][t]["kf_all"] for s in SYSTEMS] for t in QTYPES])
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=160)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=0.40)
    for (r, c), val in np.ndenumerate(mat):
        color = "white" if val > 0.24 else "black"
        ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks(range(len(SYSTEMS)))
    ax.set_xticklabels(SYSTEMS)
    ax.set_yticks(range(len(QTYPES)))
    ax.set_yticklabels(QTYPES)
    ax.set_title("Strict Accuracy (kf_all) by Question Type × System")
    fig.colorbar(im, ax=ax, label="kf_all")
    fig.tight_layout()
    fig.savefig(out / "eval_by_type_heatmap.png")
    plt.close(fig)


def plot_failures(runs: dict[str, dict], out: Path) -> None:
    counts = {s: Counter(failure_mode(r) for r in runs[s]["scores"]) for s in SYSTEMS}
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    bottom = np.zeros(len(SYSTEMS))
    x = np.arange(len(SYSTEMS))
    for mode in FAIL_ORDER:
        vals = np.array([counts[s].get(mode, 0) for s in SYSTEMS])
        ax.bar(x, vals, bottom=bottom, label=mode, color=FAIL_COLORS[mode])
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([SYS_LABELS[s] for s in SYSTEMS])
    ax.set_ylabel("Questions (n = 295)")
    ax.set_title("Failure Mode Breakdown Across A0–A5")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "eval_failure_modes.png")
    plt.close(fig)


def write_csv(runs: dict[str, dict], out_csv: Path) -> None:
    fields = [
        "system",
        "n",
        "kf_all",
        "key_fact_recall",
        "evidence_recall",
        "citation_support",
        "citation_valid",
        "abstain_rate_answerable",
        "abstain_rate_unanswerable",
        "abstention_accuracy",
        "unanswerable_precision",
        "unanswerable_recall",
        "unanswerable_f1",
        "tp_unans_abstained",
        "fn_unans_hallucinated",
        "fp_ans_abstained",
        "tn_ans_answered",
        "latency_ms_p50",
        "latency_ms_mean",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in SYSTEMS:
            m = runs[s]["metrics"]
            c = confusion_counts(runs[s]["scores"])
            w.writerow({
                "system": s,
                "n": m["n"],
                "kf_all": m["kf_all"],
                "key_fact_recall": m["key_fact_recall"],
                "evidence_recall": m["evidence_recall"],
                "citation_support": m["citation_support"],
                "citation_valid": m["citation_valid"],
                "abstain_rate_answerable": m["abstain_rate_answerable"],
                "abstain_rate_unanswerable": m["abstain_rate_unanswerable"],
                "abstention_accuracy": round(c["acc"], 4),
                "unanswerable_precision": round(c["prec"], 4),
                "unanswerable_recall": round(c["rec"], 4),
                "unanswerable_f1": round(c["f1"], 4),
                "tp_unans_abstained": c["tp"],
                "fn_unans_hallucinated": c["fn"],
                "fp_ans_abstained": c["fp"],
                "tn_ans_answered": c["tn"],
                "latency_ms_p50": m["latency_ms_p50"],
                "latency_ms_mean": m["latency_ms_mean"],
            })


def main() -> None:
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    plot_overall(runs, fig_dir)
    plot_confusion(runs, fig_dir)
    plot_hops(runs, fig_dir)
    plot_type_heatmap(runs, fig_dir)
    plot_failures(runs, fig_dir)
    out_csv = ROOT / "reports" / "eval_summary.csv"
    write_csv(runs, out_csv)
    print("Generated 5 figures in", fig_dir)
    print("Generated CSV summary:", out_csv)


if __name__ == "__main__":
    main()
