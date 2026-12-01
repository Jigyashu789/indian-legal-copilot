import pytest

from legal_copilot.features.compare import compare_legacy, compare_sections, diff_words, render_html
from legal_copilot.features.convert import RefStatus, convert_document
from legal_copilot.features.lookup import Section, SectionIndex, _join_parts
from legal_copilot.ingest.chunker import chunk_act
from legal_copilot.ingest.pdf_parser import extract_as_on, normalize, strip_front_matter
from legal_copilot.retrieval.router import StatuteRef
from tests.conftest import IPC

# Synthetic "old code" text so the comparison has both sides.
OLD_ACT = """BE it enacted:—
302. Punishment for murder.—Whoever commits murder shall be punished with death, or
imprisonment for life, and shall also be liable to fine.
"""


@pytest.fixture
def index(chunks):
    old = chunk_act(strip_front_matter(normalize(OLD_ACT)), IPC)
    return SectionIndex(chunks + old)


def test_router_handles_fir_style_lists(router):
    spans = router.find_ref_spans("Case registered u/s 302/34 IPC and sections 323, 504 IPC.")
    assert [[r.number for r in s.refs] for s in spans] == [["302", "34"], ["323", "504"]]


def test_extract_as_on():
    assert extract_as_on("The Act\n[As on the 6th October, 2025]\n...") == "6th October, 2025"
    assert extract_as_on("no date here") is None


def test_join_parts_removes_overlap():
    assert _join_parts(["abc " * 10 + "tail of part one", "tail of part one and more"]).endswith(
        "tail of part one and more"
    )


def test_section_lookup_strips_subsection(index):
    assert index.get("BNS", "6(2)").title == "Theft"
    assert index.get("bns", "4").citation_key == "BNS s.4"
    assert index.get("BNS", "999") is None


def test_diff_words_detects_changes():
    sim, ops = diff_words("punished with imprisonment for seven years", "punished with ten years")
    assert 0 < sim < 1
    assert any(o.op != "equal" for o in ops)


def test_compare_legacy_highlights_penalty_change(index, router):
    cmp = compare_legacy(StatuteRef("IPC", "302"), index, router)
    assert cmp is not None
    assert cmp.old.citation_key == "IPC s.302" and cmp.new.citation_key == "BNS s.4"
    assert "not yet verified" in cmp.mapping_note
    assert any("death" in (o.old + o.new) for o in cmp.key_changes) or cmp.similarity > 0.8
    html = render_html(cmp)
    assert "<del" in html or "<ins" in html


def test_compare_identical_sections():
    s = Section("A", "A", "section", "1", "t", None, "same words here", None)
    cmp = compare_sections(s, s)
    assert cmp.similarity == 1.0 and cmp.key_changes == []


def test_convert_document(index, router):
    fir = "FIR No. 12/2023 registered u/s 302/34 IPC. Accused also booked u/s 379 IPC and 4 BNS."
    res = convert_document(fir, router, index)
    by = {r.original: r for r in res.refs}
    assert by["IPC s.302"].status == RefStatus.MAPPED
    assert by["IPC s.302"].new_ref == "BNS s.4"
    assert by["IPC s.302"].new_title == "Punishment for murder"
    assert by["IPC s.379"].new_ref == "BNS s.6(2)"
    assert by["IPC s.34"].status == RefStatus.UNMAPPED  # not in the test mapping table
    assert by["BNS s.4"].status == RefStatus.CURRENT
    assert "302/34 IPC [→ BNS 4, IPC 34: no mapping]" in res.annotated_text
    assert "379 IPC [→ BNS 6(2)]" in res.annotated_text
    assert res.stats == {"mapped": 2, "unmapped": 1, "current": 1}


def test_convert_counts_repeats(index, router):
    res = convert_document("u/s 302 IPC ... again u/s 302 IPC", router, index)
    assert res.refs[0].occurrences == 2


# ------------------------------------------------------------------ language

from legal_copilot.features.language import detect_language, prepare_query  # noqa: E402
from legal_copilot.models import AnswerStatus  # noqa: E402
from legal_copilot.pipeline import CopilotPipeline  # noqa: E402
from tests.conftest import FakeLLM  # noqa: E402


@pytest.mark.parametrize(
    "text,lang",
    [
        ("What is the punishment for theft?", "en"),
        ("चोरी की सज़ा क्या है?", "hi"),
        ("chori ki saza kya hai?", "hinglish"),
        ("IPC 302 kya hai", "hinglish"),
        ("Is a confession to police admissible?", "en"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_prepare_query_rewrites_only_non_english():
    llm = FakeLLM("punishment for theft")
    assert prepare_query("What is theft?", llm).search_query == "What is theft?"
    p = prepare_query("chori ki saza kya hai?", llm)
    assert p.search_query == "punishment for theft" and p.language == "hinglish"
    assert prepare_query("chori ki saza kya hai?", None).search_query.startswith("chori")


def test_router_understands_dhara_and_anuchhed(router):
    refs = router.find_refs("IPC dhara 302 aur अनुच्छेद 21")
    assert {(r.act_code, r.number) for r in refs} >= {("IPC", "302"), ("COI", "21")}


class ScriptedLLM:
    """First call = query rewrite, second call = answer."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.replies.pop(0)


def test_hinglish_question_end_to_end(retriever, router, settings):
    llm = ScriptedLLM("what is dowry death", "Dahej mrityu ka matlab ... [BNS s.5]")
    ans = CopilotPipeline(retriever, router, llm, settings).ask("dahej se maut kya hoti hai?")
    assert ans.status == AnswerStatus.ANSWERED and ans.language == "hinglish"
    assert ans.citations[0].key == "BNS s.5"
    assert "Hinglish" in llm.calls[1][0]  # answer-language instruction in system prompt
    assert "query_rewrite" in ans.latency_ms


# ------------------------------------------------------------------ offence cards

from legal_copilot.features.offence_cards import (  # noqa: E402
    OffenceCardIndex,
    cards_from_rows,
    cards_from_text,
)

# Synthetic rows in the First Schedule's column layout (values are illustrative only).
ROWS = [
    [
        "Section",
        "Offence",
        "Punishment",
        "Cognizable or non-cognizable",
        "Bailable or non-bailable",
        "By what court triable",
    ],
    ["1", "2", "3", "4", "5", "6"],
    [
        "4",
        "Murder.",
        "Death or imprisonment for life",
        "Cognizable.",
        "Non-bailable.",
        "Court of Session.",
    ],
    [
        "6(2)",
        "Theft.",
        "Imprisonment for 3 years, or fine,",
        "Cognizable.",
        "Non-bailable.",
        "Any Magistrate.",
    ],
    [None, "", "or both.", "", "", ""],
    [
        "5",
        "Dowry death.",
        "Imprisonment for not less than 7 years",
        "Cognizable.",
        "Non-bailable.",
        "Court of Session.",
    ],
]


def test_cards_from_rows_merges_continuations_and_skips_headers():
    cards = cards_from_rows(ROWS)
    assert [c.section for c in cards] == ["4", "6(2)", "5"]
    theft = cards[1]
    assert theft.base_section == "6"
    assert theft.punishment.endswith("or both")
    assert theft.cognizable is True and theft.bailable is False
    assert theft.triable_by == "Any Magistrate"
    assert "Non-bailable" in theft.summary


def test_cards_from_text_fallback():
    text = """THE FIRST SCHEDULE
4 Murder. Death or imprisonment for life. Cognizable. Non-bailable. Court of Session.
7 Simple hurt. Imprisonment for 1 year, or fine. Non-cognizable. Bailable.
Any Magistrate."""
    cards = cards_from_text(text)
    assert [(c.section, c.cognizable, c.bailable) for c in cards] == [
        ("4", True, False),
        ("7", False, True),
    ]
    assert cards[0].offence == "Murder" and cards[0].punishment.startswith("Death")


def test_card_index_roundtrip(tmp_path):
    idx = OffenceCardIndex(cards_from_rows(ROWS))
    assert [c.section for c in idx.for_section("6(2)")] == ["6(2)"]
    idx.save(tmp_path / "cards.jsonl")
    assert len(OffenceCardIndex.load(tmp_path / "cards.jsonl")) == 3
    assert len(OffenceCardIndex.load(tmp_path / "missing.jsonl")) == 0


def test_pipeline_attaches_offence_card(retriever, router, settings):
    cards = OffenceCardIndex(cards_from_rows(ROWS))
    llm = FakeLLM("Theft is non-bailable [BNS s.6].")
    p = CopilotPipeline(retriever, router, llm, settings, offence_cards=cards)
    ans = p.ask("Is theft bailable? IPC 379")
    assert [c.section for c in ans.offence_cards] == ["6(2)"]
    assert "[Classification per BNSS First Schedule]" in llm.calls[0][1]
    assert ans.status == AnswerStatus.ANSWERED


def _w(x, top, text):
    return {"x0": x, "top": top, "text": text}


def test_rows_from_words_column_layout():
    from legal_copilot.features.offence_cards import _rows_from_words

    edges = [72, 108, 225, 324, 387, 459]
    words = [
        # column-number row must be skipped
        _w(87, 74, "1"),
        _w(164, 74, "2"),
        _w(272, 74, "3"),
        _w(353, 74, "4"),
        _w(421, 74, "5"),
        _w(498, 74, "6"),
        # row with the section number 1pt lower than the rest, page shifted right by ~9pt
        _w(84, 128, "74"),
        _w(117, 127, "Assault"),
        _w(234, 127, "Imprisonment"),
        _w(333, 127, "C"),
        _w(340, 127, "o"),
        _w(346, 127, "g"),
        _w(352, 127, "nizable."),
        _w(396, 127, "Non-bailable."),
        _w(468, 127, "Any"),
        _w(490, 127, "Magistrate."),
        _w(117, 140, "on woman."),
        _w(234, 140, "for 1 year."),
    ]
    rows = _rows_from_words([words], edges)
    assert len(rows) == 1
    sec, offence, punishment, cog, bail, court = rows[0]
    assert sec == "74" and offence == "Assault on woman."
    assert punishment == "Imprisonment for 1 year."
    cards = cards_from_rows(rows)
    assert cards[0].cognizable is True and cards[0].bailable is False


@pytest.mark.parametrize(
    "cell,expected",
    [
        ("C o g nizable.", True),
        ("N o n - cognizable.", False),
        ("Cognizable.", True),
        ("According as offence abetted is cognizable or non-cognizable.", None),
    ],
)
def test_tri_state_classification(cell, expected):
    from legal_copilot.features.offence_cards import _COG, _tri

    assert _tri(_COG, cell) is expected
