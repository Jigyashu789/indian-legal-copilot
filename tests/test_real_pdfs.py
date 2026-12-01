"""Integration tests on the REAL statute PDFs. Skipped unless the PDFs are present in
data/raw/india/ (they are in the repo; CI runs these)."""

import pytest

from legal_copilot.config import PROJECT_ROOT, load_corpus, load_settings
from legal_copilot.ingest.chunker import chunk_act, unit_count
from legal_copilot.ingest.pdf_parser import load_act

RAW = PROJECT_ROOT / "data" / "raw" / "india"
settings = load_settings()
corpus = load_corpus(settings.corpus)


def _need(name):
    path = RAW / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    return path


@pytest.mark.parametrize(
    "code,file,expected",
    [
        ("BNS", "bns_2023.pdf", 358),
        ("BNSS", "bnss_2023.pdf", 531),
        ("BSA", "bsa_2023.pdf", 170),
    ],
)
def test_every_section_is_parsed(code, file, expected):
    text, _ = load_act(_need(file))
    chunks = chunk_act(text, corpus.act(code))
    assert unit_count(chunks) == expected
    numbers = {c.number for c in chunks}
    assert {str(n) for n in range(1, expected + 1)} <= numbers


def test_bns_content_and_version():
    text, as_on = load_act(_need("bns_2023.pdf"))
    secs = {c.number: c for c in chunk_act(text, corpus.act("BNS"), as_on) if c.part == 0}
    assert as_on == "6th October, 2025"
    assert secs["103"].title == "Punishment for murder"
    assert "death or" in secs["103"].text and "imprisonment for life" in secs["103"].text
    assert secs["318"].title == "Cheating"
    assert secs["80"].title == "Dowry death"
    assert secs["103"].chapter == "Chapter VI"


def test_constitution_core_articles():
    text, _ = load_act(_need("constitution.pdf"))
    arts = {c.number: c for c in chunk_act(text, corpus.act("COI")) if c.part == 0}
    assert len(arts) > 450
    assert arts["21"].title == "Protection of life and personal liberty"
    assert arts["21A"].title == "Right to education"
    assert arts["51A"].title == "Fundamental duties"
    assert "395" in arts


@pytest.mark.slow
def test_offence_cards_from_bnss_first_schedule():
    pytest.importorskip("pdfplumber")
    from legal_copilot.features.offence_cards import OffenceCardIndex, extract_cards_from_pdf

    idx = OffenceCardIndex(extract_cards_from_pdf(_need("bnss_2023.pdf")))
    assert len(idx) > 400

    def card(sec):
        return idx.for_section(sec.split("(")[0]) and next(
            c for c in idx.for_section(sec.split("(")[0]) if c.section == sec
        )

    murder = card("103(1)")
    assert (murder.cognizable, murder.bailable, murder.triable_by) == (
        True,
        False,
        "Court of Session",
    )
    hurt = card("115(2)")
    assert (hurt.cognizable, hurt.bailable) == (False, True)
    defamation = card("356(2)")
    assert (defamation.cognizable, defamation.bailable) == (False, True)
    assert card("80(2)").triable_by == "Court of Session"
    assert all(c.section != "1" for c in idx.cards)
