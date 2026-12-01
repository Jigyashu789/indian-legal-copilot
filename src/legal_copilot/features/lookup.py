"""Exact section lookup over the index."""

from __future__ import annotations

from dataclasses import dataclass

from legal_copilot.models import Chunk


@dataclass
class Section:
    act_code: str
    act_name: str
    unit: str
    number: str
    title: str
    chapter: str | None
    text: str
    as_on: str | None

    @property
    def citation_key(self) -> str:
        return f"{self.act_code} {'art' if self.unit == 'article' else 's'}.{self.number}"


class SectionIndex:
    """(act, number) -> full section text, re-joining parts of long sections."""

    def __init__(self, chunks: list[Chunk]) -> None:
        parts: dict[tuple[str, str], list[Chunk]] = {}
        for c in chunks:
            parts.setdefault((c.act_code, c.number), []).append(c)
        self._sections: dict[tuple[str, str], Section] = {}
        for key, cs in parts.items():
            cs = sorted(cs, key=lambda c: c.part)
            first = cs[0]
            self._sections[key] = Section(
                act_code=first.act_code,
                act_name=first.act_name,
                unit=first.unit,
                number=first.number,
                title=first.title,
                chapter=first.chapter,
                text=_join_parts([c.text for c in cs]),
                as_on=first.as_on,
            )

    def get(self, act_code: str, number: str) -> Section | None:
        return self._sections.get((act_code.upper(), number.upper().split("(")[0].strip()))

    def __contains__(self, key: tuple[str, str]) -> bool:
        return self.get(*key) is not None

    def __len__(self) -> int:
        return len(self._sections)


def _join_parts(texts: list[str]) -> str:
    """Parts overlap by a few hundred chars; drop the duplicated prefix of each next part."""
    out = texts[0]
    for nxt in texts[1:]:
        overlap = 0
        for size in range(min(len(out), len(nxt), 400), 20, -1):
            if out.endswith(nxt[:size]):
                overlap = size
                break
        out += ("" if overlap else "\n") + nxt[overlap:]
    return out
