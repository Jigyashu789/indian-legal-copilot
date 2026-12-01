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
    m = pattern.search(text)
    if not m:
        return None
    return not m.group(1).lower().replace(" ", "").replace("-", "").startswith("non")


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
        if not (_COG.search(cog) or _BAIL.search(bail)):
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


def extract_cards_from_pdf(pdf_path: str | Path) -> list[OffenceCard]:
    import pdfplumber

    rows: list[list[str | None]] = []
    text_pages: list[str] = []
    in_schedule = False
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if not in_schedule and _SCHEDULE_START.search(text):
                in_schedule = True
            if not in_schedule:
                continue
            if _SCHEDULE_END.search(text) and rows:
                break
            text_pages.append(text)
            for table in page.extract_tables():
                rows.extend(table)
    cards = cards_from_rows(rows)
    if len(cards) < 50:  # table detection failed; use the text fallback
        logger.warning("Table extraction found %d cards; falling back to text parsing", len(cards))
        cards = cards_from_text("\n".join(text_pages)) or cards
    logger.info("Extracted %d offence cards from %s", len(cards), pdf_path)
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
