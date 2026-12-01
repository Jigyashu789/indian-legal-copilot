"""Extract and validate citations in model output against what was actually retrieved."""

from __future__ import annotations

import re
from dataclasses import dataclass

from legal_copilot.models import Citation, RetrievedChunk

_BRACKET = re.compile(r"\[([^\]]{3,120})\]")
_KEY = re.compile(r"\b([A-Z]{2,6})\s+(s|art)\.\s*(\d{1,3}[A-Z]{0,3})(?:\([0-9a-zA-Z]+\))*")


def extract_citation_keys(text: str) -> list[str]:
    """'[BNS s.318(4); BNS s.316]' -> ['BNS s.318', 'BNS s.316'] (order kept, deduped)."""
    keys: dict[str, None] = {}
    for bracket in _BRACKET.finditer(text):
        for m in _KEY.finditer(bracket.group(1)):
            keys.setdefault(f"{m.group(1)} {m.group(2)}.{m.group(3)}", None)
    return list(keys)


@dataclass
class CitationReport:
    valid: list[Citation]
    invalid: list[str]

    @property
    def precision(self) -> float:
        total = len(self.valid) + len(self.invalid)
        return len(self.valid) / total if total else 0.0


def validate_citations(answer: str, retrieved: list[RetrievedChunk]) -> CitationReport:
    by_key: dict[str, RetrievedChunk] = {}
    for rc in retrieved:
        by_key.setdefault(rc.chunk.citation_key, rc)
    valid, invalid = [], []
    for key in extract_citation_keys(answer):
        rc = by_key.get(key)
        if rc is None:
            invalid.append(key)
            continue
        c = rc.chunk
        valid.append(
            Citation(
                key=key,
                act_name=c.act_name,
                number=c.number,
                title=c.title,
                snippet=c.text[:400] + ("…" if len(c.text) > 400 else ""),
            )
        )
    return CitationReport(valid=valid, invalid=invalid)
