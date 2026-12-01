"""Convert a document's old-code references (IPC / CrPC / Evidence Act) to the new codes.

Input: an FIR, chargesheet, judgment or notes, as text. Output: every statute reference found,
its equivalent under BNS / BNSS / BSA with the new section's title, and the document annotated
in place, e.g. "u/s 302/34 IPC" -> "u/s 302/34 IPC [→ BNS 103, BNS 3(5)]".

Deterministic: references come from regex spans, equivalents from the mapping table. Nothing is
generated, so nothing can be hallucinated; unknown sections are reported as unmapped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from legal_copilot.features.lookup import SectionIndex
from legal_copilot.retrieval.router import QueryRouter, StatuteRef


class RefStatus(str, Enum):
    MAPPED = "mapped"  # old code, equivalent found
    UNMAPPED = "unmapped"  # old code, no row in the mapping table yet
    CURRENT = "current"  # already cites a current code (BNS etc.)


@dataclass
class ConvertedRef:
    original: str  # "IPC s.302"
    status: RefStatus
    new_ref: str | None = None  # "BNS s.103" (with sub-section if any, e.g. "BNS s.318(4)")
    subject: str | None = None
    new_title: str | None = None  # title from the indexed new code, if available
    verified: bool = False
    occurrences: int = 1


@dataclass
class ConversionResult:
    refs: list[ConvertedRef]
    annotated_text: str
    stats: dict[str, int] = field(default_factory=dict)


def _fmt(ref: StatuteRef) -> str:
    return f"{ref.act_code} {'art' if ref.act_code == 'COI' else 's'}.{ref.number}"


def convert_document(text: str, router: QueryRouter, index: SectionIndex) -> ConversionResult:
    spans = router.find_ref_spans(text)
    by_key: dict[str, ConvertedRef] = {}
    annotations: list[tuple[int, str]] = []

    for span in spans:
        labels = []
        for ref in span.refs:
            key = _fmt(ref)
            if key in by_key:
                by_key[key].occurrences += 1
                row = by_key[key]
            else:
                row = _convert_one(ref, router, index)
                by_key[key] = row
            if row.status == RefStatus.MAPPED:
                labels.append(row.new_ref.replace(" s.", " "))
            elif row.status == RefStatus.UNMAPPED:
                labels.append(f"{ref.act_code} {ref.number}: no mapping")
        if labels:
            annotations.append((span.end, f" [→ {', '.join(labels)}]"))

    annotated = text
    for pos, note in sorted(annotations, reverse=True):  # insert from the end to keep offsets
        annotated = annotated[:pos] + note + annotated[pos:]

    refs = list(by_key.values())
    stats = {s.value: sum(r.status == s for r in refs) for s in RefStatus}
    return ConversionResult(refs=refs, annotated_text=annotated, stats=stats)


def _convert_one(ref: StatuteRef, router: QueryRouter, index: SectionIndex) -> ConvertedRef:
    original = _fmt(ref)
    if not router.is_legacy(ref.act_code):
        sec = index.get(ref.act_code, ref.number)
        return ConvertedRef(original, RefStatus.CURRENT, new_title=sec.title if sec else None)
    m = router.mapping_for(ref)
    if m is None:
        return ConvertedRef(original, RefStatus.UNMAPPED)
    sec = index.get(m.new_act, m.new_base_section)
    return ConvertedRef(
        original,
        RefStatus.MAPPED,
        new_ref=f"{m.new_act} s.{m.new_section}",
        subject=m.subject,
        new_title=sec.title if sec else None,
        verified=m.verified,
    )
