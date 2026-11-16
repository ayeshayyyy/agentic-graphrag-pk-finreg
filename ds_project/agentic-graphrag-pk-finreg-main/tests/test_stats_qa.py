"""Statistics (#45) and QA split tooling (#40)."""

import sys
from pathlib import Path

from evaluation.stats import failure_mode, mcnemar_exact, paired_bootstrap
from jsonl_io import read_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_bootstrap_and_mcnemar():
    a = [0, 0, 1, 0, 1, 0, 0, 1, 0, 0] * 5
    b = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0] * 5
    bs = paired_bootstrap(a, b, n=2000)
    assert bs["mean_diff"] == 0.4 and bs["ci95"][0] > 0
    mc = mcnemar_exact(a, b)
    assert mc["b_only"] == 20 and mc["a_only"] == 0 and mc["p_value"] < 0.001
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0


def test_failure_modes():
    assert failure_mode({"answerable": False, "abstained": False}) == "hallucinated_on_unanswerable"
    assert failure_mode({"answerable": True, "abstained": False, "kf_all": 0.0, "evidence_recall": 0.0}) == "retrieval_miss"
    assert failure_mode({"answerable": True, "abstained": False, "kf_all": 0.0, "evidence_recall": 1.0,
                         "citation_valid": 1.0}) == "wrong_or_partial_value"


def test_split_is_stratified_and_locked(tmp_path, monkeypatch):
    import qa_tools

    from contracts.models import QAItem

    src = tmp_path / "all.jsonl"
    with open(src, "w", encoding="utf-8") as f:
        for i in range(40):
            q = QAItem(qa_id=f"q{i:03d}", question="q?", answer="a", key_facts=["x"],
                       evidence_spans=[{"doc_id": "d", "page": 1, "quote": "x"}], type="fee_lookup" if i % 2 else "amendment",
                       hops=1 + i % 2, answerable=True, split="dev")
            f.write(q.model_dump_json() + "\n")
    monkeypatch.setattr(qa_tools, "ROOT", tmp_path)
    qa_tools.split(str(src))
    dev = read_jsonl(tmp_path / "data/qa/dev.jsonl")
    test = read_jsonl(tmp_path / "data/qa/test.jsonl")
    assert len(dev) == 12 and len(test) == 28
    assert {q["split"] for q in dev} == {"dev"} and {q["split"] for q in test} == {"test"}
    assert {q["type"] for q in dev} == {"fee_lookup", "amendment"}
    assert (tmp_path / "data/qa/test.sha256").exists()
