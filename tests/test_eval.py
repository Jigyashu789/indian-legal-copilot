import json
import random

import pytest

from legal_copilot.eval import metrics as M
from legal_copilot.eval.calibrate import best_threshold, sweep
from legal_copilot.eval.closed_book import classify_citations, extract_loose_citations
from legal_copilot.eval.dataset import EvalItem
from legal_copilot.eval.generate import (
    assign_ids_and_dedupe,
    direct_lookup_items,
    mapping_items,
    semantic_items,
)
from legal_copilot.eval.jsonutil import parse_json_object
from legal_copilot.eval.judge import LLMJudge
from legal_copilot.eval.runner import (
    check_thresholds,
    render_report,
    run_closed_book,
    run_rag,
    run_retrieval,
    summarize,
)
from legal_copilot.pipeline import CopilotPipeline
from tests.conftest import FakeLLM

# ------------------------------------------------------------------ metrics


def test_hit_and_mrr():
    assert M.hit_at_k(["B"], ["A", "B", "C"], 1) == 0.0
    assert M.hit_at_k(["B"], ["A", "B", "C"], 3) == 1.0
    assert M.reciprocal_rank(["C"], ["A", "B", "C"]) == pytest.approx(1 / 3)
    assert M.reciprocal_rank(["Z"], ["A"]) == 0.0


def test_percentile():
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3
    assert M.percentile([], 50) is None


def test_refusal_metrics():
    m = M.refusal_metrics([True, True, False, False], [True, False, True, False])
    assert m["refusal_recall"] == 0.5
    assert m["unsafe_answer_rate"] == 0.5
    assert m["false_refusal_rate"] == 0.5


# ------------------------------------------------------------------ parsing


def test_parse_json_object_handles_fences_and_chatter():
    assert parse_json_object('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('blah {"q": "x?"} blah') == {"q": "x?"}
    assert parse_json_object("no json") is None


def test_closed_book_citation_extraction_and_buckets():
    text = "Murder is punished under [IPC s.302], now [BNS s.103]; see also BNS 999 and CrPC 41."
    keys = extract_loose_citations(text)
    assert keys == ["IPC s.302", "BNS s.103", "BNS s.999", "CRPC s.41"]
    buckets = classify_citations(keys, ["BNS s.103"], {"BNS s.103", "BNS s.101"})
    assert buckets == {"correct": 1, "outdated": 2, "nonexistent": 1, "other": 0}


# ------------------------------------------------------------------ dataset generation


def test_semantic_generation_filters_leaky_questions(chunks):
    long_chunks = [c.model_copy(update={"text": c.text * 6}) for c in chunks]
    good = FakeLLM(
        '{"question": "What happens if a woman dies over a dowry demand?", '
        '"answer": "It is dowry death."}'
    )
    items = semantic_items(long_chunks, good, 2, random.Random(0))
    assert items and all(i.category == "semantic" and i.expected_citations for i in items)

    leaky = FakeLLM('{"question": "What does section 5 say about this?", "answer": "x"}')
    assert semantic_items(long_chunks, leaky, 2, random.Random(0)) == []


def test_direct_and_mapping_items(chunks, mappings):
    direct = direct_lookup_items(chunks, 3, random.Random(1))
    assert all(i.expected_citations[0].split()[0] in {"BNS", "COI"} for i in direct)
    keys = {c.citation_key for c in chunks}
    mapped = mapping_items(mappings, keys)
    assert {i.expected_citations[0] for i in mapped} == {"BNS s.4", "BNS s.6"}
    assert mapping_items(mappings, keys, verified_only=True) == []


def test_ids_and_dedupe():
    a = EvalItem(id="", question="Same q?", category="semantic")
    b = EvalItem(id="", question="same  Q", category="semantic")
    c = EvalItem(id="", question="Other", category="manual")
    out = assign_ids_and_dedupe([a, b, c])
    assert [i.id for i in out] == ["semantic-001", "manual-001"]


# ------------------------------------------------------------------ runner


@pytest.fixture
def items():
    return [
        EvalItem(
            id="s1",
            question="what is dowry death",
            category="semantic",
            expected_citations=["BNS s.5"],
            reference_answer="Death within 7 years...",
        ),
        EvalItem(
            id="m1",
            question="What replaced IPC 302?",
            category="legacy_mapping",
            expected_citations=["BNS s.4"],
        ),
        EvalItem(
            id="o1",
            question="cryptocurrency taxation rules for startups",
            category="out_of_scope",
            should_refuse=True,
        ),
    ]


def test_retrieval_run_and_summary(retriever, router, settings, items):
    p = CopilotPipeline(retriever, router, FakeLLM("unused"), settings)
    results = [run_retrieval(p, it) for it in items]
    s = summarize(results)["overall"]
    assert s["hit@5"] == 1.0
    assert s["refusal_recall"] == 1.0
    assert s["false_refusal_rate"] == 0.0
    assert results[1].pinned  # IPC 302 routed to BNS 4


def test_rag_run_with_judge(retriever, router, settings, items):
    p = CopilotPipeline(retriever, router, FakeLLM("It is dowry death [BNS s.5]."), settings)
    judge = LLMJudge(FakeLLM('{"faithfulness": 5, "correctness": 4, "reason": "ok"}'))
    r = run_rag(p, items[0], judge)
    assert r.cited == ["BNS s.5"] and r.faithfulness == 1.0 and r.correctness == 0.75
    s = summarize([r])["overall"]
    assert s["correct_citation_rate"] == 1.0
    assert s["citation_precision"] == 1.0


def test_closed_book_baseline_counts_outdated(items):
    llm = FakeLLM("Murder is punished under IPC 302 [IPC s.302].")
    r = run_closed_book("fake", llm, items[1], indexed={"BNS s.4"})
    assert r.citation_buckets["outdated"] == 1
    s = summarize([r])["overall"]
    assert s["correct_citation_rate"] == 0.0
    assert s["outdated_citation_share"] == 1.0


def test_report_and_thresholds(retriever, router, settings, items):
    p = CopilotPipeline(retriever, router, FakeLLM("unused"), settings)
    summaries = {"copilot": summarize([run_retrieval(p, it) for it in items])}
    md = render_report(summaries, {"date": "x", "dataset": "d", "n_items": 3, "mode": "retrieval"})
    assert "| hit@5 |" in md and "By category" in md
    overall = summaries["copilot"]["overall"]
    assert check_thresholds(overall, {"min": {"hit@5": 0.5}}) == []
    assert check_thresholds(overall, {"min": {"hit@5": 1.1}})
    json.dumps(summaries)  # serialisable


def test_calibration_prefers_separating_threshold():
    from legal_copilot.eval.runner import ItemResult

    def r(score, refuse):
        return ItemResult(
            id="x",
            category="c",
            question="q",
            should_refuse=refuse,
            expected=[],
            system="copilot-retrieval",
            refused=False,
            best_rerank_score=score,
        )

    results = [r(5.0, False), r(4.0, False), r(-4.0, True), r(-5.0, True)]
    best = best_threshold(sweep(results))
    assert -4.0 < best["threshold"] <= 4.0
    assert best["refusal_balanced_accuracy"] == 1.0
