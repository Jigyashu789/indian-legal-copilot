import pytest

from legal_copilot.generation.citations import extract_citation_keys, validate_citations
from legal_copilot.generation.prompts import INSUFFICIENT
from legal_copilot.models import AnswerStatus
from legal_copilot.pipeline import CopilotPipeline
from tests.conftest import FakeLLM


def make(retriever, router, settings, reply):
    return CopilotPipeline(retriever, router, FakeLLM(reply), settings)


def test_extract_citation_keys_handles_subsections_and_lists():
    text = "Death or life [BNS s.103(1)]. See also [BNS s.101; COI art.21A] and [note]."
    assert extract_citation_keys(text) == ["BNS s.103", "BNS s.101", "COI art.21A"]


def test_validate_flags_hallucinated_citation(retriever):
    chunks = retriever.retrieve("punishment for murder").chunks
    report = validate_citations("Life imprisonment [BNS s.4] [BNS s.999]", chunks)
    assert [c.key for c in report.valid] == ["BNS s.4"]
    assert report.invalid == ["BNS s.999"]
    assert report.precision == pytest.approx(0.5)


def test_answer_with_valid_citation(retriever, router, settings):
    p = make(retriever, router, settings, "Death or imprisonment for life, and fine [BNS s.4].")
    ans = p.ask("What is the punishment for murder?")
    assert ans.status == AnswerStatus.ANSWERED
    assert ans.citations[0].key == "BNS s.4"
    assert "total" in ans.latency_ms


def test_legacy_section_question_gets_mapping_and_pinned_context(retriever, router, settings):
    p = make(retriever, router, settings, "It is now BNS section 4 [BNS s.4].")
    ans = p.ask("IPC 302 is now which section?")
    assert ans.mappings[0].new_section == "4"
    prompt = p.llm.calls[0][1]
    assert "IPC s.302 → BNS s.4" in prompt
    assert "[BNS s.4]" in prompt


def test_refuses_when_retrieval_is_weak(retriever, router, settings):
    p = make(retriever, router, settings, "should never be called")
    ans = p.ask("cryptocurrency taxation rules for startups")
    assert ans.status == AnswerStatus.REFUSED
    assert p.llm.calls == []  # saved an LLM call


def test_refuses_when_model_says_insufficient(retriever, router, settings):
    ans = make(retriever, router, settings, INSUFFICIENT).ask("punishment for murder")
    assert ans.status == AnswerStatus.REFUSED


def test_strict_mode_refuses_uncited_answer(retriever, router, settings):
    ans = make(retriever, router, settings, "Probably ten years.").ask("punishment for murder")
    assert ans.status == AnswerStatus.REFUSED


def test_non_strict_mode_marks_ungrounded(retriever, router, settings):
    settings.generation.strict_citations = False
    ans = make(retriever, router, settings, "Probably ten years.").ask("punishment for murder")
    assert ans.status == AnswerStatus.UNGROUNDED
