"""Detects explicit statute references ("IPC 420", "section 103 of BNS", "Article 21")
and resolves repealed-code sections to their new equivalents via the mapping table.

Explicit references are 'pinned' into the context so the answer always sees the exact
provision the user asked about, regardless of how semantic search ranks it.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from legal_copilot.config import CorpusConfig
from legal_copilot.models import SectionMapping

_NUM = r"(\d{1,3}[A-Z]{0,2})\b"
_SEC = r"(?:sections?|secs?\.?|s\.|u/s\.?|dhara|धारा)"


@dataclass(frozen=True)
class StatuteRef:
    act_code: str
    number: str


@dataclass
class RefSpan:
    start: int
    end: int
    refs: list[StatuteRef]


_LIST_SPLIT = re.compile(r"\s*(?:,|/|&|\band\b)\s*", re.I)


@dataclass
class RouteResult:
    refs: list[StatuteRef] = field(default_factory=list)
    pinned: list[StatuteRef] = field(default_factory=list)
    mappings: list[SectionMapping] = field(default_factory=list)


def load_mappings(path: str | Path | None) -> list[SectionMapping]:
    if not path or not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        SectionMapping(
            old_act=r["old_act"].strip().upper(),
            old_section=r["old_section"].strip().upper(),
            new_act=r["new_act"].strip().upper(),
            new_section=r["new_section"].strip(),
            subject=r["subject"].strip(),
            verified=r.get("verified", "").strip().lower() == "true",
            notes=r.get("notes", "").strip(),
        )
        for r in rows
    ]


class QueryRouter:
    def __init__(self, corpus: CorpusConfig, mappings: list[SectionMapping]) -> None:
        self.corpus = corpus
        self.mappings = mappings
        self._by_old = {(m.old_act, m.old_section): m for m in mappings}
        self._legacy = {a.code for a in corpus.legacy_acts}

        # Map every surface form (code or alias) to its act code. Longest first so
        # "indian evidence act" wins over "evidence act".
        surface: dict[str, str] = {}
        for act in corpus.all_acts:
            if act.unit == "article":
                continue  # articles handled by their own pattern
            surface[act.code.lower()] = act.code
            for alias in act.aliases:
                surface[alias.lower()] = act.code
        self._surface = surface
        alt = "|".join(re.escape(s) for s in sorted(surface, key=len, reverse=True))
        act = rf"(?:the\s+)?({alt})\b"
        act_year = rf"{act}(?:\s*,?\s*\d{{4}})?"  # "BNS, 2023 section 103"
        num_list = r"(\d{1,3}[A-Z]{0,2}(?:\s*(?:,|/|&|\band\b)\s*\d{1,3}[A-Z]{0,2})+)\b"
        # (regex, act group, number group, is_list). Lists first so "302/34 IPC" wins over "34 IPC".
        self._patterns = [
            # FIR style: "u/s 302/34 IPC", "sections 323, 504 and 506 of the IPC"
            (re.compile(rf"(?:{_SEC}\s*)?{num_list}\s*(?:,\s*)?(?:of\s+)?{act}", re.I), 2, 1, True),
            # "IPC 302/34", "IPC sections 323, 504"
            (re.compile(rf"\b{act_year}\s*(?:,\s*)?{_SEC}?\s*{num_list}", re.I), 1, 2, True),
            # "section 420 of the IPC", "s. 420 IPC", "u/s 420 IPC"
            (re.compile(rf"{_SEC}\s*{_NUM}\s*(?:,\s*)?(?:of\s+)?{act}", re.I), 2, 1, False),
            # "IPC section 420", "BNS 103"
            (re.compile(rf"\b{act_year}\s*(?:,\s*)?{_SEC}?\s*{_NUM}", re.I), 1, 2, False),
            # "420 IPC"
            (re.compile(rf"\b{_NUM}\s+{act}", re.I), 2, 1, False),
        ]
        self._article = re.compile(
            r"(?:\barticles?|\barts?\.|\banuchhed|अनुच्छेद)\s*(\d{1,3}[A-Z]{0,2}(?:\s*(?:,|/|&|\band\b)\s*"
            r"\d{1,3}[A-Z]{0,2})*)\b",
            re.I,
        )
        self._constitution = next((a.code for a in corpus.all_acts if a.unit == "article"), None)

    def find_ref_spans(self, text: str) -> list[RefSpan]:
        """All references with their character spans; overlapping matches resolved to the
        longest one (so "302/34 IPC" is one span with two refs, not two spans)."""
        found: list[RefSpan] = []
        for pattern, act_group, num_group, is_list in self._patterns:
            for m in pattern.finditer(text):
                code = self._surface[m.group(act_group).lower()]
                nums = _LIST_SPLIT.split(m.group(num_group)) if is_list else [m.group(num_group)]
                refs = [StatuteRef(code, n.strip().upper()) for n in nums if n.strip()]
                found.append(RefSpan(m.start(), m.end(), refs))
        if self._constitution:
            for m in self._article.finditer(text):
                nums = [n.strip() for n in _LIST_SPLIT.split(m.group(1)) if n.strip()]
                refs = [StatuteRef(self._constitution, n.upper()) for n in nums]
                found.append(RefSpan(m.start(), m.end(), refs))
        found.sort(key=lambda s: (s.start, -(s.end - s.start)))
        kept: list[RefSpan] = []
        for span in found:
            if kept and span.start < kept[-1].end:
                continue  # overlaps a longer/earlier match
            kept.append(span)
        return kept

    def find_refs(self, query: str) -> list[StatuteRef]:
        seen: dict[StatuteRef, None] = {}
        for span in self.find_ref_spans(query):
            for ref in span.refs:
                seen.setdefault(ref, None)
        return list(seen)

    def mapping_for(self, ref: StatuteRef) -> SectionMapping | None:
        return self._by_old.get((ref.act_code, ref.number))

    def is_legacy(self, act_code: str) -> bool:
        return act_code in self._legacy

    def route(self, query: str) -> RouteResult:
        result = RouteResult(refs=self.find_refs(query))
        pinned: dict[StatuteRef, None] = {}
        for ref in result.refs:
            pinned.setdefault(ref, None)  # harmless if the act isn't indexed
            if ref.act_code in self._legacy:
                mapping = self._by_old.get((ref.act_code, ref.number))
                if mapping:
                    result.mappings.append(mapping)
                    pinned.setdefault(StatuteRef(mapping.new_act, mapping.new_base_section), None)
        result.pinned = list(pinned)
        return result
