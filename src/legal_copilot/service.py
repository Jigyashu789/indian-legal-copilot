"""One facade over every capability; the API, MCP server and UI all call this."""

from __future__ import annotations

from dataclasses import asdict

from legal_copilot.features.compare import compare_legacy, compare_sections, render_html
from legal_copilot.features.convert import convert_document
from legal_copilot.features.lookup import SectionIndex
from legal_copilot.models import Answer
from legal_copilot.pipeline import CopilotPipeline
from legal_copilot.retrieval.router import StatuteRef


class CopilotService:
    def __init__(self, pipeline: CopilotPipeline) -> None:
        self.pipeline = pipeline
        self.sections = SectionIndex(pipeline.retriever.store.chunks)

    # -- Q&A ---------------------------------------------------------------------------
    @property
    def llm_available(self) -> bool:
        from legal_copilot.pipeline import NullLLM

        return not isinstance(self.pipeline.llm, NullLLM)

    def ask(self, question: str) -> Answer:
        return self.pipeline.ask(question)

    def search(self, question: str) -> dict:
        """Retrieval only (no LLM): the most relevant sections, with old-to-new mappings.
        Used when no LLM key is configured or the LLM provider fails."""
        prepared = self.pipeline.prepare_query(question)
        route = self.pipeline.router.route(f"{question}\n{prepared.search_query}")
        res = self.pipeline.retriever.retrieve(prepared.search_query, pinned=route.pinned)
        seen: dict[str, dict] = {}
        for rc in res.chunks:
            c = rc.chunk
            if c.citation_key not in seen:
                sec = self.sections.get(c.act_code, c.number)
                seen[c.citation_key] = {
                    "key": c.citation_key,
                    "act": c.act_name,
                    "title": c.title,
                    "text": sec.text if sec else c.text,
                    "pinned": rc.pinned,
                }
        return {
            "sufficient": res.sufficient,
            "sections": list(seen.values()),
            "mappings": [m.model_dump() for m in route.mappings],
        }

    # -- exact lookup --------------------------------------------------------------------
    def section(self, act_code: str, number: str) -> dict | None:
        sec = self.sections.get(act_code, number)
        if sec is None:
            return None
        out = asdict(sec)
        out["citation_key"] = sec.citation_key
        cards = self.offence(number) if act_code.upper() == self.pipeline.offence_act else []
        out["offence_cards"] = cards
        return out

    # -- document conversion ---------------------------------------------------------
    def convert(self, text: str) -> dict:
        res = convert_document(text, self.pipeline.router, self.sections)
        return {
            "refs": [asdict(r) | {"status": r.status.value} for r in res.refs],
            "annotated_text": res.annotated_text,
            "stats": res.stats,
        }

    # -- old vs new ------------------------------------------------------------------------
    def compare(
        self,
        old_act: str,
        old_number: str,
        new_act: str | None = None,
        new_number: str | None = None,
    ) -> dict | None:
        if new_act and new_number:
            old = self.sections.get(old_act, old_number)
            new = self.sections.get(new_act, new_number)
            cmp = compare_sections(old, new) if old and new else None
        else:
            cmp = compare_legacy(
                StatuteRef(old_act.upper(), old_number.upper()), self.sections, self.pipeline.router
            )
        if cmp is None:
            return None
        return {
            "old": {"key": cmp.old.citation_key, "title": cmp.old.title, "text": cmp.old.text},
            "new": {"key": cmp.new.citation_key, "title": cmp.new.title, "text": cmp.new.text},
            "similarity": round(cmp.similarity, 3),
            "key_changes": [asdict(o) for o in cmp.key_changes],
            "mapping_note": cmp.mapping_note,
            "diff_html": render_html(cmp),
        }

    # -- offence classification ------------------------------------------------------
    def offence(self, number: str) -> list[dict]:
        return [
            c.model_dump() | {"summary": c.summary}
            for c in self.pipeline.offence_cards.for_section(number)
        ]

    def stats(self) -> dict:
        return {
            "chunks": len(self.pipeline.retriever.store.chunks),
            "sections": len(self.sections),
            "offence_cards": len(self.pipeline.offence_cards),
            "mappings": len(self.pipeline.router.mappings),
        }
