"""Prompt templates. Kept in one place so prompt changes are reviewable and testable."""

from __future__ import annotations

from legal_copilot.models import RetrievedChunk, SectionMapping

INSUFFICIENT = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = f"""You are an assistant that explains Indian statutes using ONLY the provided \
statute excerpts.

Rules:
1. Base every statement on the excerpts. Do not use outside knowledge, case law or guesses.
2. Cite after each claim using the exact key shown in the excerpt header, e.g. [BNS s.103] \
or [COI art.21]. Never cite a key that is not in the excerpts.
3. If the excerpts do not contain the answer, reply with exactly: {INSUFFICIENT}
4. Quote punishments, time limits and numbers exactly as written.
5. Be concise: a direct answer first, then the key conditions or exceptions.
6. Do not give personal legal advice or predict case outcomes."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for rc in chunks:
        c = rc.chunk
        header = f"[{c.citation_key}] {c.act_name} — {c.unit.title()} {c.number}: {c.title}"
        if c.part:
            header += f" (part {c.part + 1})"
        if c.as_on:
            header += f" [text as on {c.as_on}]"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def format_mappings(mappings: list[SectionMapping]) -> str:
    if not mappings:
        return ""
    lines = ["Old-to-new section mapping (from the official comparison table):"]
    for m in mappings:
        lines.append(
            f"- {m.old_act} s.{m.old_section} → {m.new_act} s.{m.new_section} ({m.subject})"
        )
    return "\n".join(lines) + "\n\n"


def build_user_prompt(
    question: str, chunks: list[RetrievedChunk], mappings: list[SectionMapping]
) -> str:
    return (
        f"{format_mappings(mappings)}"
        f"Statute excerpts:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\nAnswer (with citations):"
    )
