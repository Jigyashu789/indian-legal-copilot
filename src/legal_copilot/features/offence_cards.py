"""Offence fact cards from the BNSS First Schedule ("Classification of Offences").

For every BNS offence the schedule lists: punishment, cognizable / non-cognizable,
bailable / non-bailable, and the court that tries it. General chatbots often get
bailable-vs-non-bailable wrong; here it is read from the official table, not generated.

Parsing strategy:
  1. pdfplumber table extraction on the schedule pages (preferred), then
  2. a line-based fallback for pages where table detection fails.
Rows whose first cell is empty continue the previous row (multi-line cells).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_SECTION = re.compile(r"^\s*(\d{1,3}[A-Z]{0,2}(?:\s*\(\s*[0-9a-z]+\s*\))*)\s*\.?\s*$")
_SCHEDULE_START = re.compile(r"THE\s+FIRST\s+SCHEDULE", re.I)
_SCHEDULE_END = re.compile(
    r"THE\s+SECOND\s+SCHEDULE|II\.?\s*[—–-]?\s*CLASSIFICATION OF OFFENCES"
    r"\s+AGAINST\s+OTHER\s+LAWS",
    re.I,
)
_COG = re.compile(r"\b(non[\s-]*cognizable|cognizable)\b", re.I)
_BAIL = re.compile(r"\b(non[\s-]*bailable|bailable)\b", re.I)
_COURT = re.compile(
    r"(Court of Session|Magistrate of the first class|Any Magistrate|Chief Judicial Magistrate|"
    r"Court by which the offence[^.;\n]*|Metropolitan Magistrate|Special Court[^.;\n]*|"
    r"High Court|Magistrate of the second class)",
    re.I,
)


class OffenceCard(BaseModel):
    section: str  # as printed, e.g. "103(1)"
    base_section: str  # "103"
    offence: str
    punishment: str
    cognizable: bool | None
    bailable: bool | None
    triable_by: str
    classification_raw: str = ""  # original cells, for transparency
    source: str = "BNSS, First Schedule"

    @property
    def summary(self) -> str:
        cog = {True: "Cognizable", False: "Non-cognizable", None: "Cognizability not stated"}
        bail = {True: "Bailable", False: "Non-bailable", None: "Bailability not stated"}
        return (
            f"BNS s.{self.section} ({self.offence}): {self.punishment}. "
            f"{cog[self.cognizable]}; {bail[self.bailable]}; triable by {self.triable_by}."
        )


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip(" .;")


def _tri(pattern: re.Pattern, text: str) -> bool | None:
    """Classify a cell by how it STARTS, ignoring spaces (the PDF letter-spaces words:
    'C o g nizable.', 'N o n - cognizable.'). Cells like 'According as offence abetted is
    cognizable or non-cognizable' don't start with the keyword and stay None (it depends)."""
    word = "cognizable" if "cogn" in pattern.pattern else "bailable"
    flat = re.sub(r"[\s.\-–—]+", "", text).lower()
    if flat.startswith("non" + word):
        return False
    if flat.startswith(word):
        return True
    return None


def cards_from_rows(rows: Iterable[list[str | None]]) -> list[OffenceCard]:
    """Rows are [section, offence, punishment, cognizable, bailable, court]."""
    merged: list[list[str]] = []
    for row in rows:
        cells = [_clean(c) for c in list(row) + [""] * (6 - len(row))][:6]
        if not any(cells):
            continue
        if _SECTION.match(cells[0]):
            merged.append(cells)
        elif merged and not cells[0]:
            merged[-1] = [f"{a} {b}".strip() for a, b in zip(merged[-1], cells, strict=True)]
    cards = []
    for sec, offence, punishment, cog, bail, court in merged:
        # A classification word can spill into the neighbouring column when columns are
        # tight ("Imprisonment for Cognizable 3 years"); recover it from there.
        if _tri(_COG, cog) is None and (m := _COG.search(punishment)):
            cog, punishment = m.group(0), _clean(punishment.replace(m.group(0), " "))
        if not _BAIL.search(bail) and (m := _BAIL.search(cog)) and _COG.search(cog):
            bail = m.group(0)
        court = _clean(" ".join(dict.fromkeys(_clean(x) for x in court.split(". ") if x)))
        flat = re.sub(r"\s+", "", f"{cog}{bail}").lower()
        if not ("cogniz" in flat or "bailable" in flat or "accordingas" in flat):
            continue  # header row, column-number row ("1 2 3 4 5 6") or junk
        sec = re.sub(r"\s+", "", sec)
        cards.append(
            OffenceCard(
                section=sec,
                base_section=re.match(r"\d+[A-Z]*", sec).group(),
                offence=offence,
                punishment=punishment,
                cognizable=_tri(_COG, cog),
                bailable=_tri(_BAIL, bail),
                triable_by=court or "not stated",
                classification_raw=" | ".join([cog, bail, court]),
            )
        )
    return cards


_LINE_ROW = re.compile(r"^\s*(\d{1,3}[A-Z]{0,2}(?:\(\d+\))*)\s+(.+)$")


def cards_from_text(text: str) -> list[OffenceCard]:
    """Fallback for flattened text: a row starts with a section number and is complete once
    cognizability, bailability and a court have all appeared."""
    cards, current = [], None
    for line in text.splitlines():
        m = _LINE_ROW.match(line)
        if m and (current is None or _row_complete(current[1])):
            if current:
                cards.append(_card_from_blob(*current))
            current = [m.group(1), m.group(2)]
        elif current:
            current[1] += " " + line.strip()
    if current:
        cards.append(_card_from_blob(*current))
    return [c for c in cards if c is not None]


def _row_complete(blob: str) -> bool:
    return bool(_COG.search(blob) and _BAIL.search(blob) and _COURT.search(blob))


def _card_from_blob(section: str, blob: str) -> OffenceCard | None:
    cog, bail, court = _COG.search(blob), _BAIL.search(blob), _COURT.search(blob)
    if not (cog and bail and court):
        return None
    head = blob[: min(cog.start(), bail.start())]
    # The offence description and punishment are not separable reliably in flat text;
    # the punishment usually starts with "Imprisonment", "Death", "Fine" or "Same as".
    pm = re.search(
        r"\b(Death|Imprisonment|Fine|Same as|Simple imprisonment|"
        r"Community service)\b",
        head,
    )
    offence = head[: pm.start()] if pm else head
    punishment = head[pm.start() :] if pm else ""
    return OffenceCard(
        section=section,
        base_section=re.match(r"\d+[A-Z]*", section).group(),
        offence=_clean(offence),
        punishment=_clean(punishment),
        cognizable=_tri(_COG, cog.group(0)),
        bailable=_tri(_BAIL, bail.group(0)),
        triable_by=_clean(court.group(0)),
        classification_raw=_clean(blob[min(cog.start(), bail.start()) :]),
    )


def _column_edges(words: list[dict], n_cols: int = 6) -> list[float]:
    """Left edges of the table columns: text is left-aligned, so the x0 values of words pile
    up at each column's left edge. Take the n strongest, well-separated peaks."""
    from collections import Counter

    hist = Counter(round(w["x0"] / 3) * 3 for w in words)
    peaks: list[float] = []
    for x, _ in hist.most_common():
        if all(abs(x - p) > 25 for p in peaks):
            peaks.append(x)
        if len(peaks) == n_cols:
            break
    return sorted(peaks)


def _rows_from_words(
    pages_words: list[list[dict]], edges: list[float] | list[list[float]]
) -> list[list[str]]:
    """Assign words to columns by x position; a new row starts when column 1 holds a
    section number. Lines are grouped by their vertical position."""
    rows: list[list[str]] = []
    skipping = False
    per_page = edges and isinstance(edges[0], list)
    for page_idx, words in enumerate(pages_words):
        page_edges = edges[page_idx] if per_page else edges
        # Group into visual lines by proximity (cells of one row can differ by 1-2 pt).
        lines: list[list[dict]] = []
        for w in sorted(words, key=lambda w: w["top"]):
            if lines and abs(w["top"] - lines[-1][0]["top"]) <= 3.5:
                lines[-1].append(w)
            else:
                lines.append([w])
        for line in lines:
            cells = [""] * len(page_edges)
            for w in sorted(line, key=lambda w: w["x0"]):
                col = max((i for i, e in enumerate(page_edges) if w["x0"] >= e - 4), default=0)
                cells[col] = f"{cells[col]} {w['text']}".strip()
            if cells[0] == "1" and cells[1].startswith("2"):
                skipping = True  # the "1 2 3 4 5 6" column-number row: not an offence
            elif cells[0] and _SECTION.match(cells[0]):
                rows.append(cells)
                skipping = False
            elif rows and not cells[0] and not skipping:
                rows[-1] = [f"{a} {b}".strip() for a, b in zip(rows[-1], cells, strict=True)]
    return rows


def _despace(s: str) -> str:
    """'C o g nizable' -> 'Cognizable' (the PDF letter-spaces some words)."""
    return re.sub(r"(?<=\b\w) (?=\w\b)", "", s).replace("N o n -", "Non-")


def extract_cards_from_pdf(pdf_path: str | Path) -> list[OffenceCard]:
    import pdfplumber

    pages_words: list[list[dict]] = []
    text_pages: list[str] = []
    in_schedule = False
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if not in_schedule and _SCHEDULE_START.search(text) and "CLASSIFICATION" in text:
                in_schedule = True
            if not in_schedule:
                continue
            end = _SCHEDULE_END.search(text)
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
            # Drop the running header/footer (page numbers etc.).
            words = [w for w in words if 40 < w["top"] < page.height - 45]
            # Isolated page numbers near the bottom ("180"). Header lines and the
            # "1 2 3 4 5 6" column-number row need no special handling: they carry no
            # classification and are dropped by cards_from_rows.
            words = [w for w in words if not (w["text"].isdigit() and w["top"] > page.height - 90)]
            if end:
                end_top = next((w["top"] for w in words if w["text"].startswith("II.")), None)
                if end_top is not None:
                    words = [w for w in words if w["top"] < end_top - 1]
            pages_words.append(words)
            text_pages.append(text)
            if end:
                break
    # Document-wide column edges. Pages are sometimes shifted a few points to the RIGHT;
    # since a word is assigned to the right-most edge it has passed, a rightward shift never
    # moves it into the wrong column, so one set of (left-most) edges is the robust choice.
    global_edges = _column_edges([w for ws in pages_words for w in ws])
    edges = global_edges
    rows = _rows_from_words(pages_words, edges)
    rows = [[*r[:3], _despace(r[3]), _despace(r[4]), _despace(r[5])] for r in rows]
    cards = cards_from_rows(rows)
    if len(cards) < 50:  # layout not recognised; fall back to flat text
        logger.warning("Column parsing found %d cards; falling back to text parsing", len(cards))
        cards = cards_from_text("\n".join(text_pages)) or cards
    logger.info(
        "Extracted %d offence cards from %s (column edges %s)", len(cards), pdf_path, global_edges
    )
    return cards


class OffenceCardIndex:
    def __init__(self, cards: list[OffenceCard]) -> None:
        self.cards = cards
        self._by_base: dict[str, list[OffenceCard]] = {}
        for c in cards:
            self._by_base.setdefault(c.base_section, []).append(c)

    def for_section(self, number: str) -> list[OffenceCard]:
        return self._by_base.get(number.upper().split("(")[0].strip(), [])

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for c in self.cards:
                f.write(c.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> OffenceCardIndex:
        p = Path(path)
        if not p.exists():
            return cls([])
        lines = p.read_text(encoding="utf-8").splitlines()
        return cls([OffenceCard(**json.loads(x)) for x in lines if x.strip()])

    def __len__(self) -> int:
        return len(self.cards)
