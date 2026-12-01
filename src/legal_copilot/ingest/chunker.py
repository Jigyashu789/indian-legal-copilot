"""Section-aware chunking of statute text.

Bare acts follow a stable layout:

    CHAPTER VI
    OF OFFENCES AFFECTING THE HUMAN BODY
    103. Punishment for murder.—(1) Whoever commits murder shall be punished ...

We split on section headings so every chunk maps to exactly one citable unit.
Footnotes ("1. Subs. by Act 12 of 2019...") look like headings too, so a heading is
only accepted if its number moves forward from the previous section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from legal_copilot.config import ActConfig
from legal_copilot.models import Chunk

# "103. Punishment for murder.—(1) Whoever..."  /  "21A. Right to education.—The State..."
SECTION_HEADING = re.compile(
    # Titles can wrap onto up to two more lines before the "—" that ends them.
    # Optional amendment footnote marker before the number: "2[21A. Right to education.—"
    r"^[ \t]*(?:\d{1,2}\[)?(?P<num>\d{1,3}[A-Z]{0,3})\.(?:\s*[—–]\s*|\s*)"
    # Optional footnote marker before the title: "334. 3 [Reservation of seats ...]"
    r"(?:\d{1,2}\s*)?\[?\s*"
    r"(?P<title>[A-Z](?:[^\n—–]|\n(?!\s*\d{1,3}[A-Z]{0,3}\.\s)){1,300}?)\.?\s*[—–]+\s*"
    r"(?P<rest>.*)$",
    re.MULTILINE,
)
CHAPTER_HEADING = re.compile(r"^(CHAPTER|PART)\s+([IVXLC]+[A-Z]?)\b\.?\s*$", re.MULTILINE)

MAX_CHARS = 2400  # ~600 tokens; longer sections are split with overlap
OVERLAP_CHARS = 300
MAX_FORWARD_GAP = 60  # tolerate omitted sections and the odd missed heading
# Amendment footnotes: "1. Subs. by Act 12 of 2019", "2. Ins. by ...", "3. Omitted by ..."
_FN = r"(?:Subs|Ins|Omitted|Added|Rep|Renumbered|Cl|The words)\b"
FOOTNOTE = re.compile(rf"^{_FN}", re.I)
FOOTNOTE_LINE = re.compile(rf"^\d{{1,3}}\.\s*{_FN}[^\n]*$", re.I | re.M)


@dataclass
class _Heading:
    start: int
    body_start: int
    number: str
    title: str


def _int_part(number: str) -> int:
    return int(re.match(r"\d+", number).group())


def _find_headings(text: str) -> list[_Heading]:
    headings: list[_Heading] = []
    last_num = 0
    for m in SECTION_HEADING.finditer(text):
        num = _int_part(m.group("num"))
        if FOOTNOTE.match(m.group("title")):
            continue
        # Must move forward (or stay, for 21 -> 21A) and not jump absurdly far.
        if num < last_num or (headings and num - last_num > MAX_FORWARD_GAP):
            continue
        if num == last_num and m.group("num") == (headings[-1].number if headings else None):
            continue
        headings.append(
            _Heading(
                start=m.start(),
                body_start=m.start("rest"),
                number=m.group("num"),
                title=re.sub(r"\s+", " ", m.group("title")).strip().rstrip(".] ").strip(),
            )
        )
        last_num = num
    return headings


def _chapter_at(text: str, pos: int, chapters: list[tuple[int, str]]) -> str | None:
    current = None
    for start, label in chapters:
        if start > pos:
            break
        current = label
    return current


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            # Prefer to break at a paragraph or sentence boundary.
            window = text[start:end]
            cut = max(window.rfind("\n("), window.rfind(". "))
            if cut > MAX_CHARS // 2:
                end = start + cut + 1
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - OVERLAP_CHARS
    return parts


def chunk_act(text: str, act: ActConfig, as_on: str | None = None) -> list[Chunk]:
    """Split one act's text into section-level chunks."""
    headings = _find_headings(text)
    chapters = [
        (m.start(), f"{m.group(1).title()} {m.group(2)}") for m in CHAPTER_HEADING.finditer(text)
    ]
    chunks: list[Chunk] = []
    for i, h in enumerate(headings):
        end = headings[i + 1].start if i + 1 < len(headings) else len(text)
        body = text[h.body_start : end]
        # Drop a trailing chapter heading that belongs to the next section.
        body = CHAPTER_HEADING.split(body)[0] if CHAPTER_HEADING.search(body) else body
        body = FOOTNOTE_LINE.sub("", body)
        body = re.sub(r"\n{2,}", "\n", body).strip()
        chapter = _chapter_at(text, h.start, chapters)
        for part_idx, part_text in enumerate(_split_long(body)):
            chunks.append(
                Chunk(
                    chunk_id=f"{act.code}:{h.number}:{part_idx}",
                    act_code=act.code,
                    act_name=act.name,
                    unit=act.unit,
                    number=h.number,
                    title=h.title,
                    chapter=chapter,
                    part=part_idx,
                    text=part_text,
                    as_on=as_on,
                )
            )
    return chunks


def unit_count(chunks: list[Chunk]) -> int:
    return len({c.number for c in chunks})
