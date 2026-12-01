"""Shared data models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from legal_copilot.features.offence_cards import OffenceCard


class Chunk(BaseModel):
    """A retrievable unit of law: one section/article, or a part of a long one."""

    chunk_id: str  # e.g. "BNS:103:0"
    act_code: str  # e.g. "BNS"
    act_name: str
    unit: str  # "section" | "article"
    number: str  # "103", "21A"
    title: str
    chapter: str | None = None
    part: int = 0  # >0 when a long section was split
    text: str
    as_on: str | None = None  # version date printed on the source PDF ("6th October, 2025")

    @property
    def citation_key(self) -> str:
        abbr = "art" if self.unit == "article" else "s"
        return f"{self.act_code} {abbr}.{self.number}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # final score used for ranking
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    pinned: bool = False  # forced in by an explicit section reference


class SectionMapping(BaseModel):
    old_act: str
    old_section: str
    new_act: str
    new_section: str
    subject: str
    verified: bool = False
    notes: str = ""

    @property
    def new_base_section(self) -> str:
        """'318(4)' -> '318' (sub-section stripped for lookup)."""
        return self.new_section.split("(")[0].strip()


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    REFUSED = "refused"  # not enough evidence in the corpus
    UNGROUNDED = "ungrounded"  # model answered without valid citations (non-strict mode)


class Citation(BaseModel):
    key: str  # "BNS s.103"
    act_name: str
    number: str
    title: str
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    mappings: list[SectionMapping] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)  # LLM token counts
    as_on: dict[str, str] = Field(default_factory=dict)  # act code -> text version date
    language: str = "en"  # language the answer was written in
    offence_cards: list[OffenceCard] = Field(default_factory=list)
    disclaimer: str = (
        "This is general legal information generated from statute text, not legal advice. "
        "Consult a qualified advocate for your situation."
    )
