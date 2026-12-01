"""Side-by-side comparison of an old provision and its replacement (e.g. IPC 420 vs BNS 318).

Pure text diff (difflib, word level): no LLM, so the highlighted changes are exactly what
changed in the statute text, never a model's paraphrase.
"""

from __future__ import annotations

import difflib
import html
import re
from dataclasses import dataclass, field

from legal_copilot.features.lookup import Section, SectionIndex
from legal_copilot.retrieval.router import QueryRouter, StatuteRef

_TOKEN = re.compile(r"\S+")
_NUMERIC = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|hundred|thousand|lakh|"
    r"crore|life|death|years?|months?|days?|fine|rupees)\b",
    re.I,
)


@dataclass
class DiffOp:
    op: str  # equal | insert | delete | replace
    old: str = ""
    new: str = ""


@dataclass
class Comparison:
    old: Section
    new: Section
    similarity: float  # 0-1, word level
    ops: list[DiffOp]
    key_changes: list[DiffOp] = field(default_factory=list)  # changes touching numbers/penalties
    mapping_note: str | None = None


def diff_words(old_text: str, new_text: str) -> tuple[float, list[DiffOp]]:
    a, b = _TOKEN.findall(old_text), _TOKEN.findall(new_text)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    ops = [
        DiffOp(tag, " ".join(a[i1:i2]), " ".join(b[j1:j2]))
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
    ]
    return sm.ratio(), ops


def compare_sections(old: Section, new: Section, mapping_note: str | None = None) -> Comparison:
    sim, ops = diff_words(old.text, new.text)
    key = [o for o in ops if o.op != "equal" and _NUMERIC.search(o.old + " " + o.new)]
    return Comparison(old, new, sim, ops, key, mapping_note)


def compare_legacy(
    old_ref: StatuteRef, index: SectionIndex, router: QueryRouter
) -> Comparison | None:
    """Look up the replacement via the mapping table, then diff. None if either side missing."""
    mapping = router.mapping_for(old_ref)
    if mapping is None:
        return None
    old = index.get(old_ref.act_code, old_ref.number)
    new = index.get(mapping.new_act, mapping.new_base_section)
    if old is None or new is None:
        return None
    note = f"{mapping.old_act} s.{mapping.old_section} → {mapping.new_act} s.{mapping.new_section}"
    if not mapping.verified:
        note += " (mapping not yet verified against the official table)"
    return compare_sections(old, new, note)


def render_html(cmp: Comparison) -> str:
    """Inline diff: deletions struck through in red, insertions in green."""
    out = []
    for o in cmp.ops:
        if o.op in ("delete", "replace") and o.old:
            out.append(f'<del style="background:#fdd">{html.escape(o.old)}</del>')
        if o.op in ("insert", "replace") and o.new:
            out.append(
                f'<ins style="background:#dfd;text-decoration:none">{html.escape(o.new)}</ins>'
            )
        if o.op == "equal":
            out.append(html.escape(o.old))
    return " ".join(out)
