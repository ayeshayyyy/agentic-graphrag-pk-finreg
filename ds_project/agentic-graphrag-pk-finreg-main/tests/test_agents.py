"""Agent flow end to end on a tiny in-memory corpus, a hashing embedder and a canned LLM."""

import re

import numpy as np

from agents.answer import ABSTAIN, Context, fuse, numbers_in, validate
from agents.flow import SYSTEMS, Runner, coverage
from agents.query import parse_query
from contracts.models import Chunk, Edge, MetricTuple, Node
from evaluation.metrics import aggregate, fact_present, score_item
from kg.graph import KG
from llm import CannedLLM
from retrieval.index import ChunkStore, Retriever


class HashEmbedder:
    dim = 256

    def docs(self, texts, batch_size=32):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, hash(w) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)

    def query(self, text):
        return self.docs([text])[0]


P = "hbl-614f617c3c2f-p00001"
C1 = "hbl-614f617c3c2f-c00001"
C2 = "federal-1b611d31c667-c00002"
P2 = "federal-1b611d31c667-p00002"


def corpus():
    chunks = [
        Chunk(chunk_id=P, doc_id="hbl-614f617c3c2f", section="Part A: IMPORTS > 4 L/C Amendment Charges", pages=[4],
              text="HBL SOBC | Part A: IMPORTS > 4 L/C Amendment Charges\nL/C Amendment Charges\nCharges: Rs. 1,400/- Flat",
              token_count=30),
        Chunk(chunk_id=C1, parent_id=P, doc_id="hbl-614f617c3c2f", section="Part A: IMPORTS > 4 L/C Amendment Charges",
              pages=[4], text="HBL SOBC | L/C Amendment Charges\nCharges: Rs. 1,400/- Flat", token_count=20),
        Chunk(chunk_id=P2, doc_id="federal-1b611d31c667", section="s.149 Salary", pages=[333],
              text="Income Tax Ordinance | s.149 Salary\n(1) Every employer shall deduct tax at the average rate of tax.",
              token_count=30),
        Chunk(chunk_id=C2, parent_id=P2, doc_id="federal-1b611d31c667", section="s.149 Salary", pages=[333],
              text="Income Tax Ordinance | s.149 Salary\n(1) Every employer shall deduct tax at the average rate of tax.",
              token_count=30),
    ]
    store = ChunkStore(chunks)
    emb = HashEmbedder()
    retr = Retriever(store, vectors=emb.docs([c.text for c in store.children]), embedder=emb)
    kg = KG()
    kg.add_node(Node(node_id="doc:hbl-614f617c3c2f", type="Regulation", canonical_name="HBL SOBC July-December 2026",
                     properties={"doc_id": "hbl-614f617c3c2f", "publisher": "HBL", "regulator": "BANK",
                                 "status": "active", "version_date": "2026-H2", "family": "conventional"}))
    kg.add_node(Node(node_id="doc:federal-1b611d31c667", type="Regulation", canonical_name="Income Tax Ordinance, 2001",
                     properties={"doc_id": "federal-1b611d31c667", "regulator": "FBR", "status": "active"}))
    kg.add_node(Node(node_id="prod:x", type="Product", canonical_name="HBL L/C Amendment Charges",
                     properties={"doc_id": "hbl-614f617c3c2f", "path": ["Part A: IMPORTS", "4 L/C Amendment Charges"],
                                 "chunk_ids": [C1]}))
    m = MetricTuple(entity="HBL | Part A: IMPORTS > 4 L/C Amendment Charges", metric="Charges", value="Rs. 1,400/- Flat",
                    unit="PKR", year_or_limit="2026-H2", chunk_id=C1, doc_id="hbl-614f617c3c2f",
                    table_id="t", page=4)
    kg.add_node(Node(node_id="met:1", type="Metric", canonical_name="Charges: Rs. 1,400/- Flat", properties=m.model_dump()))
    kg.add_node(Node(node_id="prov:federal-1b611d31c667:149", type="Provision", canonical_name="ITO s.149 Salary",
                     properties={"doc_id": "federal-1b611d31c667", "number": "149", "title": "s.149 Salary",
                                 "chunk_ids": [C2]}))
    for src, rel, dst, cid in (("prod:x", "PART_OF", "doc:hbl-614f617c3c2f", C1), ("prod:x", "LIMIT_SET_TO", "met:1", C1),
                               ("prov:federal-1b611d31c667:149", "PART_OF", "doc:federal-1b611d31c667", C2)):
        kg.add_edge(Edge(src=src, relation=rel, dst=dst, chunk_id=cid, section="s", page=1, extractor="rules:table",
                         confidence=1.0))
    return store, retr, kg


def cite_first_block(system, user):
    ids = re.findall(r"^\[([^\]]+)\]$", user, re.MULTILINE)
    text = user
    num = re.search(r"Rs\. [\d,]+/- Flat", text)
    if num:
        return f"The charge is {num.group(0)} [{ids[0]}]."
    return f"Tax is deducted at the average rate of tax [{ids[0]}]."


def test_parse_query():
    q = parse_query("What does HBL charge for an L/C amendment in July to December 2026 under section 149?")
    assert q.banks == ["HBL"] and "fee" in q.intents and q.sections == ["149"] and q.period == "2026-H2"


def test_validator_catches_bad_citations_and_numbers():
    ctx = Context(blocks=[(C1, "Charges: Rs. 1,400/- Flat")])
    assert validate(f"It is Rs. 1,400/- [{C1}].", ctx) == []
    assert any("not in context" in e for e in validate("It is Rs. 1,400 [hbl-614f617c3c2f-c00099].", ctx))
    assert any("numbers" in e for e in validate(f"It is Rs. 2,000 [{C1}].", ctx))
    assert validate(ABSTAIN, ctx) == []
    # a copied format example: cites a real block, no numbers, but nothing in it comes from the block
    copied = f"The applicant must attach a copy of the approval letter [{C1}]."
    assert any("not supported" in e for e in validate(copied, ctx, "What is the L/C amendment fee?"))
    assert validate(f"The L/C amendment charges are Rs. 1,400/- flat [{C1}].",
                    Context(blocks=[(C1, "L/C Amendment Charges\nCharges: Rs. 1,400/- Flat")]),
                    "What is the L/C amendment fee?") == []
    assert numbers_in("Rs. 1,400/- and 0.1%") == {"1400", "0.1%"}


def test_uncited_correct_answer_is_attributed_not_abstained():
    """GPU failure pattern: right answer without citation, then INSUFFICIENT_CONTEXT on the retry."""
    from agents.answer import synthesize

    ctx = Context(blocks=[(C2, "Salary\nEvery employer shall deduct tax at the average rate of tax."),
                          (C1, "L/C Amendment Charges\nCharges: Rs. 1,400/- Flat")])
    replies = iter(["The L/C amendment charge is **Rs. 1,400/- Flat**.", ABSTAIN])
    llm = CannedLLM(lambda s, u: next(replies))
    ans, cites, abstained, trace = synthesize(llm, "What is the L/C amendment fee?", ctx)
    assert not abstained and cites == [C1] and "1,400" in ans and "**" not in ans
    assert any(t["step"] == "attribute" and not t["errors"] for t in trace)
    # a wrong number is never rescued by attribution
    replies2 = iter(["The L/C amendment charge is Rs. 2,000/- Flat.", "Still Rs. 2,000/- Flat."])
    _, _, abst2, trace2 = synthesize(CannedLLM(lambda s, u: next(replies2)), "What is the L/C amendment fee?", ctx)
    assert any(t["step"] == "validate" for t in trace2) or abst2


def test_full_flow_and_baseline_answer_with_valid_citations():
    store, retr, kg = corpus()
    llm = CannedLLM(cite_first_block)
    for system in ("A4", "A0", "A2"):
        r = Runner(SYSTEMS[system], llm, retriever=retr, kg=kg)
        a = r.answer("What does HBL charge for an L/C amendment?")
        assert "1,400" in a.text and a.citations and not a.abstained, (system, a.text)
        assert a.citations[0] in store.by_id
        steps = [t["step"] for t in a.trace]
        if system != "A0":
            assert steps[:4] == ["parse", "link", "traverse", "coverage"]
            assert a.evidence_subgraph["nodes"]


def test_metrics_scoring():
    assert fact_present("Rs. 1,400", "The fee is Rs. 1,400/- flat")
    assert not fact_present("Rs. 1,400", "The fee is Rs. 1,500")
    qa = {"qa_id": "q", "type": "fee_lookup", "hops": 1, "answerable": True, "key_facts": ["Rs. 1,400"],
          "evidence_spans": [{"doc_id": "d", "page": 4, "quote": "Rs. 1,400/- Flat"}]}
    rec = {"answer": {"text": f"Rs. 1,400/- [{C1}]", "abstained": False, "latency_ms": 5, "citations": [C1],
                      "trace": []},
           "context": [{"id": C1, "doc_id": "d", "pages": [4], "text": "Charges: Rs. 1,400/- Flat"}]}
    s = score_item(qa, rec)
    assert s["kf_all"] == 1.0 and s["evidence_recall"] == 1.0 and s["citation_support"] == 1.0
    agg = aggregate([s])
    assert agg["kf_all"] == 1.0 and agg["by_type"]["fee_lookup"]["n"] == 1


def test_fuse_respects_budget():
    store, _, _ = corpus()
    ctx = fuse(store, [(C1, 1.0), (C2, 0.5)], budget=35)
    assert ctx.tokens <= 35 and len(ctx.blocks) == 1


def test_coverage_flags_gaps():
    q = parse_query("What does HBL charge for cheque book issuance?")
    _, gaps = coverage(q, "nothing relevant", 1, [], None)
    assert gaps
