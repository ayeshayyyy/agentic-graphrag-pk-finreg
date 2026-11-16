"""LLM extraction plumbing with a fake model: batching, constrained fallback, evidence check, resume."""

import json

from contracts.models import Chunk
from jsonl_io import read_jsonl
from kg.llm_extract import Extraction, evidence_ok, run, score_against_gold
from llm.backends import CannedLLM, extract_json, parse_model

TEXT = "Ord | s.149 Salary > (1)\n(1) Every employer paying salary shall deduct tax at the average rate."
GOOD = json.dumps({"facts": [
    {"relation": "APPLIES_TO", "object": "employer", "evidence": "Every employer paying salary"},
    {"relation": "LIMIT_SET_TO", "object": "50%", "evidence": "at a rate of fifty per cent"},  # not in text
]})


class BatchFake(CannedLLM):
    name = "fake"

    def __init__(self):
        super().__init__(lambda s, u: GOOD)
        self.batches = 0

    def generate_batch(self, pairs, max_new_tokens=512):
        self.batches += 1
        # second item in each batch is broken JSON -> must be redone one by one
        return [GOOD if i % 2 == 0 else "oops {" for i in range(len(pairs))]


def chunks(n):
    return [Chunk(chunk_id=f"c{i}", parent_id="p", doc_id="d", section="s.149", pages=[3], text=TEXT,
                  token_count=30) for i in range(n)]


def test_extract_json_balanced():
    assert extract_json('noise {"a": {"b": "}"}} tail') == '{"a": {"b": "}"}}'
    assert parse_model('```json\n{"facts": [],}\n```', Extraction) == Extraction(facts=[])


def test_evidence_check():
    assert evidence_ok("Every employer  paying salary", TEXT)
    assert not evidence_ok("at a rate of fifty per cent", TEXT)


def test_run_batches_falls_back_and_resumes(tmp_path):
    out = tmp_path / "x.jsonl"
    llm = BatchFake()
    run(llm, chunks(5), out, batch=4, limit=3)
    recs = read_jsonl(out)
    assert [r["chunk_id"] for r in recs] == ["c0", "c1", "c2"]
    assert all(r["json_ok"] for r in recs)
    assert all(len(r["facts"]) == 1 and r["dropped_no_evidence"] == 1 for r in recs)
    run(llm, chunks(5), out, batch=4)  # resume: only c3, c4 left
    recs = read_jsonl(out)
    assert [r["chunk_id"] for r in recs] == ["c0", "c1", "c2", "c3", "c4"]


def test_gold_scoring(tmp_path):
    gold = tmp_path / "g.jsonl"
    pred = tmp_path / "p.jsonl"
    gold.write_text(json.dumps({"chunk_id": "c0", "facts": [
        {"relation": "APPLIES_TO", "object": "employer"}, {"relation": "LIMIT_SET_TO", "object": "average rate"}]}) + "\n")
    pred.write_text(json.dumps({"chunk_id": "c0", "facts": [
        {"relation": "APPLIES_TO", "object": "every employer"}, {"relation": "EXCEPTED_IF", "object": "x"}]}) + "\n")
    s = score_against_gold(pred, gold)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
