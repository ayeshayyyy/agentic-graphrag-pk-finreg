"""Gradio demo (issues #47, #48, #49).

    python app/app.py --cached            # replays stored answers, no GPU, no model download
    python app/app.py --llm ollama:qwen2.5:1.5b     # live on CPU (slow)
    python app/app.py --llm hf:Qwen/Qwen2.5-1.5B-Instruct --share   # live on a Colab/Kaggle T4

Cached mode reads data/demo/cached_answers.jsonl (written by scripts/cache_demo_answers.py or by any
evaluation run). Shows the cited answer, the route taken, the evidence subgraph (PyVis) and links to
the source sections. Not legal or compliance advice.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from jsonl_io import iter_lines

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CACHE = ROOT / "data" / "demo" / "cached_answers.jsonl"
DISCLAIMER = ("**Research prototype. Not legal, tax or compliance advice.** Answers come from a fixed snapshot of "
              "FBR and bank documents and may be out of date or wrong. Always check the cited source.")
COLORS = {"Provision": "#4C78A8", "Regulation": "#72B7B2", "Product": "#F58518", "Metric": "#54A24B",
          "Entity": "#B279A2", "RequiredDocument": "#E45756", "Condition": "#9D755D", "Regulator": "#666666"}


def snapshot_date() -> str:
    import csv

    dates = []
    with open(ROOT / "data" / "raw" / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dates.append(r.get("retrieved_at", "")[:10])
    return max(d for d in dates if d) if dates else "unknown"


def subgraph_html(sub: dict) -> str:
    if not sub or not sub.get("nodes"):
        return "<p><i>No graph evidence (vector-only route or baseline).</i></p>"
    from pyvis.network import Network

    net = Network(height="420px", width="100%", directed=True, notebook=False, cdn_resources="in_line")
    ids = set()
    for n in sub["nodes"]:
        ids.add(n["id"])
        net.add_node(n["id"], label=n["name"][:40], title=f"{n['type']}: {n['name']}",
                     color=COLORS.get(n["type"], "#999999"), size=10 + 15 * min(1.0, n.get("score", 0.5)))
    for e in sub.get("edges", []):
        if e["src"] in ids and e["dst"] in ids:
            net.add_edge(e["src"], e["dst"], label=e["relation"], title=f"{e['relation']} (p.{e['page']}, {e['extractor']})")
    net.set_options('{"physics": {"stabilization": {"iterations": 120}}, "edges": {"font": {"size": 9}}}')
    page = net.generate_html()
    return f'<iframe style="width:100%;height:440px;border:0" srcdoc="{html.escape(page)}"></iframe>'


def sources_md(answer: dict, store) -> str:
    lines = []
    for cid in answer.get("citations", []):
        c = store.by_id.get(cid) if store else None
        if c:
            lines.append(f"- `{cid}`: {c.section} (pages {', '.join(map(str, c.pages))})")
        else:
            lines.append(f"- `{cid}`")
    return "\n".join(lines) or "_No citations._"


def load_cache() -> dict[str, dict]:
    out = {}
    if CACHE.exists():
        for line in iter_lines(CACHE):
            r = json.loads(line)
            out[r["question"].strip().lower()] = r
    return out


def build(args):
    import gradio as gr

    cache = load_cache()
    runner = store = None
    try:
        from retrieval.index import ChunkStore

        store = ChunkStore.load()
    except FileNotFoundError:
        store = None
    if not args.cached:
        from agents.flow import make_runner
        from llm import get_llm

        runner = make_runner(args.system, get_llm(args.llm))
        store = runner.store

    def ask(question: str):
        q = question.strip()
        if not q:
            return "", "", "", ""
        if args.cached:
            rec = cache.get(q.lower())
            if rec is None:
                return ("_Cached mode: this question has no stored answer. Pick one of the examples._", "", "", "")
            answer = rec["answer"]
        else:
            answer = runner.answer(q).model_dump()
        route = next((t.get("route") for t in reversed(answer["trace"]) if t.get("step") == "context"), "")
        meta = f"**Route:** {route} · **Latency:** {answer['latency_ms']} ms · **Abstained:** {answer['abstained']}"
        return answer["text"], meta, sources_md(answer, store), subgraph_html(answer.get("evidence_subgraph", {}))

    examples = [r["question"] for r in cache.values()][:12]
    with gr.Blocks(title="PK FinReg GraphRAG") as demo:
        gr.Markdown(f"# Pakistani financial regulation QA (Agentic GraphRAG)\n{DISCLAIMER}\n\n"
                    f"Corpus snapshot: **{snapshot_date()}** · Mode: **{'cached' if args.cached else args.llm}**")
        q = gr.Textbox(label="Question", placeholder="e.g. What does HBL charge for an L/C amendment?")
        btn = gr.Button("Ask", variant="primary")
        ans = gr.Markdown(label="Answer")
        meta = gr.Markdown()
        with gr.Row():
            src = gr.Markdown(label="Sources")
            graph = gr.HTML(label="Evidence subgraph")
        if examples:
            gr.Examples(examples, inputs=q)
        btn.click(ask, q, [ans, meta, src, graph])
        q.submit(ask, q, [ans, meta, src, graph])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--llm", default="ollama:qwen2.5:1.5b")
    ap.add_argument("--system", default="A4")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build(args).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
