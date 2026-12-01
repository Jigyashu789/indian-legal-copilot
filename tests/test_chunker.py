from legal_copilot.ingest import chunker
from legal_copilot.ingest.pdf_parser import normalize, strip_front_matter
from tests.conftest import BNS, SAMPLE_ACT


def test_front_matter_removed():
    text = strip_front_matter(SAMPLE_ACT)
    assert text.startswith("BE it enacted")
    assert "ARRANGEMENT OF SECTIONS" not in text


def test_sections_parsed_with_titles(chunks):
    bns = {c.number: c for c in chunks if c.act_code == "BNS"}
    assert list(bns) == ["1", "2", "3", "4", "5", "6"]
    assert bns["4"].title == "Punishment for murder"
    assert "imprisonment for life" in bns["4"].text
    assert bns["4"].citation_key == "BNS s.4"


def test_footnote_not_treated_as_section(chunks):
    # "1. Subs. by Act 5 of 2020" appears after section 2 and must be ignored.
    assert sum(1 for c in chunks if c.act_code == "BNS" and c.number == "1") == 1


def test_chapter_assigned(chunks):
    bns = {c.number: c for c in chunks if c.act_code == "BNS"}
    assert bns["1"].chapter == "Chapter I"
    assert bns["5"].chapter == "Chapter VI"


def test_constitution_articles(chunks):
    coi = {c.number: c for c in chunks if c.act_code == "COI"}
    assert set(coi) == {"21", "21A"}
    assert coi["21A"].citation_key == "COI art.21A"


def test_page_numbers_removed():
    assert "\n12\n" not in normalize("a\n12\nb")


def test_long_section_split_with_overlap(monkeypatch):
    monkeypatch.setattr(chunker, "MAX_CHARS", 200)
    monkeypatch.setattr(chunker, "OVERLAP_CHARS", 40)
    body = " ".join(f"Sentence number {i} about evidence." for i in range(40))
    text = f"BE it enacted:—\n7. Long section.—{body}\n"
    parts = chunker.chunk_act(text, BNS)
    assert len(parts) > 1
    assert all(p.number == "7" for p in parts)
    assert [p.part for p in parts] == list(range(len(parts)))
