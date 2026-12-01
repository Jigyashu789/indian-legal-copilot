from legal_copilot.retrieval.bm25 import BM25
from legal_copilot.retrieval.fusion import reciprocal_rank_fusion
from legal_copilot.retrieval.router import StatuteRef


def test_bm25_prefers_matching_doc():
    bm = BM25(["dowry death of a woman", "theft of movable property", "murder punishment"])
    assert bm.top_k("dowry death", 1)[0][0] == 0
    assert bm.top_k("unrelated words", 3) == []


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1  # ranked high in both lists
    assert {d for d, _ in fused} == {1, 2, 3, 4}


def test_hybrid_finds_relevant_section(retriever):
    res = retriever.retrieve("what is dowry death")
    assert res.sufficient
    assert res.chunks[0].chunk.citation_key == "BNS s.5"


def test_pinned_reference_always_first(retriever):
    res = retriever.retrieve("tell me about this", pinned=[StatuteRef("BNS", "6")])
    assert res.chunks[0].pinned
    assert res.chunks[0].chunk.number == "6"
    assert res.sufficient  # pinned evidence counts as sufficient


def test_irrelevant_query_marked_insufficient(retriever):
    res = retriever.retrieve("cryptocurrency taxation rules for startups")
    assert not res.sufficient


def test_router_detects_reference_styles(router):
    cases = {
        "punishment under section 302 of the IPC": StatuteRef("IPC", "302"),
        "IPC 302 now?": StatuteRef("IPC", "302"),
        "what is 379 IPC": StatuteRef("IPC", "379"),
        "s. 4 BNS": StatuteRef("BNS", "4"),
        "Indian Penal Code section 302": StatuteRef("IPC", "302"),
        "Article 21A of the constitution": StatuteRef("COI", "21A"),
    }
    for query, expected in cases.items():
        assert expected in router.find_refs(query), query


def test_router_ignores_years(router):
    assert router.find_refs("the Sample Sanhita, 2023 explained") == []


def test_router_maps_legacy_to_new(router):
    route = router.route("What replaced IPC 379?")
    assert [m.new_section for m in route.mappings] == ["6(2)"]
    assert StatuteRef("BNS", "6") in route.pinned  # sub-section stripped for lookup
