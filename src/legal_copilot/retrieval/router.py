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
_SEC = r"(?:sections?|secs?\.?|s\.|u/s\.?)"


@dataclass(frozen=True)
class StatuteRef:
    act_code: str
    number: str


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
        self._patterns = [
            # "section 420 of the IPC", "s. 420 IPC", "u/s 420 IPC"
            (re.compile(rf"{_SEC}\s*{_NUM}\s*(?:,\s*)?(?:of\s+)?{act}", re.I), 2, 1),
            # "IPC section 420", "BNS 103"
            (re.compile(rf"\b{act}\s*(?:,\s*)?{_SEC}?\s*{_NUM}", re.I), 1, 2),
            # "420 IPC"
            (re.compile(rf"\b{_NUM}\s+{act}", re.I), 2, 1),
        ]
        self._article = re.compile(rf"\b(?:articles?|art\.)\s*{_NUM}", re.I)
        self._constitution = next((a.code for a in corpus.all_acts if a.unit == "article"), None)

    def find_refs(self, query: str) -> list[StatuteRef]:
        seen: dict[StatuteRef, None] = {}
        for pattern, act_group, num_group in self._patterns:
            for m in pattern.finditer(query):
                code = self._surface[m.group(act_group).lower()]
                seen.setdefault(StatuteRef(code, m.group(num_group).upper()), None)
        if self._constitution:
            for m in self._article.finditer(query):
                seen.setdefault(StatuteRef(self._constitution, m.group(1).upper()), None)
        return list(seen)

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
