"""Service facade + MCP tool functions (MCP SDK itself not required for these tests)."""

import pytest

from legal_copilot import mcp_server
from legal_copilot.features.offence_cards import OffenceCardIndex, cards_from_rows
from legal_copilot.ingest.chunker import chunk_act
from legal_copilot.ingest.pdf_parser import normalize, strip_front_matter
from legal_copilot.pipeline import CopilotPipeline
from legal_copilot.retrieval.dense import VectorStore
from legal_copilot.retrieval.hybrid import HybridRetriever
from legal_copilot.service import CopilotService
from tests.conftest import IPC, FakeLLM, HashEmbedder, OverlapReranker
from tests.test_features import OLD_ACT, ROWS


@pytest.fixture
def service(chunks, router, settings):
    all_chunks = chunks + chunk_act(strip_front_matter(normalize(OLD_ACT)), IPC)
    emb = HashEmbedder()
    store = VectorStore(all_chunks, emb.embed_documents([c.text for c in all_chunks]))
    retriever = HybridRetriever(
        store, emb, settings.retrieval, OverlapReranker(), settings.reranker
    )
    p = CopilotPipeline(
        retriever,
        router,
        FakeLLM("Death or life [BNS s.4]."),
        settings,
        OffenceCardIndex(cards_from_rows(ROWS)),
    )
    return CopilotService(p)


def test_service_capabilities(service):
    assert service.stats()["sections"] == 9
    sec = service.section("BNS", "4")
    assert sec["title"] == "Punishment for murder" and sec["offence_cards"][0]["section"] == "4"
    assert service.convert("u/s 302 IPC")["stats"]["mapped"] == 1
    cmp = service.compare("IPC", "302")
    assert cmp["old"]["key"] == "IPC s.302" and cmp["new"]["key"] == "BNS s.4"
    assert service.compare("IPC", "999") is None
    assert service.offence("6(2)")[0]["bailable"] is False


def test_mcp_tools(service):
    out = mcp_server.ask_indian_law("punishment for murder", service=service)
    assert out["status"] == "answered" and out["citations"][0]["key"] == "BNS s.4"
    assert mcp_server.lookup_section("BNS", "999", service=service)["error"]
    assert "diff_html" not in mcp_server.compare_old_and_new("IPC", "302", service=service)
    assert mcp_server.convert_old_sections("302 IPC", service=service)["refs"]
    assert mcp_server.offence_classification("4", service=service)


def test_mcp_public_signature_hides_service():
    import inspect

    sig = inspect.signature(mcp_server._public(mcp_server.lookup_section))
    assert list(sig.parameters) == ["act", "number"]


def test_search_without_llm(service):
    res = service.search("IPC 302 punishment")
    pinned = [x["key"] for x in res["sections"] if x["pinned"]]
    assert pinned == ["IPC s.302", "BNS s.4"]  # old text and its replacement
    assert res["mappings"][0]["new_section"] == "4"
    assert service.llm_available
