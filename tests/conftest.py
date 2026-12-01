"""Shared fixtures. Tests use a small SYNTHETIC statute and fake models, so they run
in seconds with no downloads, no GPU and no API key (CI-friendly)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from legal_copilot.config import (
    ActConfig,
    CorpusConfig,
    GenerationSettings,
    RerankerSettings,
    RetrievalSettings,
    Settings,
)
from legal_copilot.ingest.chunker import chunk_act
from legal_copilot.models import SectionMapping
from legal_copilot.retrieval.bm25 import tokenize
from legal_copilot.retrieval.dense import VectorStore
from legal_copilot.retrieval.hybrid import HybridRetriever
from legal_copilot.retrieval.router import QueryRouter

# Synthetic text in bare-act layout. NOT real statute text; it only exercises parsing.
SAMPLE_ACT = """THE SAMPLE SANHITA
ARRANGEMENT OF SECTIONS
1. Short title.
2. Definitions.
3. Murder.
4. Punishment for murder.
BE it enacted by Parliament as follows:—
CHAPTER I
PRELIMINARY
1. Short title and commencement.—(1) This Sanhita may be called the Sample Sanhita.
(2) It shall come into force on the notified date.
2. Definitions.—In this Sanhita, "document" means any matter recorded on any substance.
1. Subs. by Act 5 of 2020, s. 2.
CHAPTER VI
OF OFFENCES AFFECTING THE HUMAN BODY
3. Murder.—Culpable homicide is murder if the act is done with the intention of causing death.
4. Punishment for murder.—(1) Whoever commits murder shall be punished with death or
imprisonment for life, and shall also be liable to fine.
5. Dowry death.—Where the death of a woman is caused within seven years of her marriage
in connection with a demand for dowry, such death shall be called dowry death.
12
6. Theft.—Whoever intending to take dishonestly any movable property out of the possession
of any person without consent moves that property is said to commit theft.
"""

CONSTITUTION_SAMPLE = """WE, THE PEOPLE OF INDIA, having solemnly resolved
PART III
FUNDAMENTAL RIGHTS
21. Protection of life and personal liberty.—No person shall be deprived of his life or
personal liberty except according to procedure established by law.
21A. Right to education.—The State shall provide free and compulsory education to children.
"""

BNS = ActConfig(
    code="BNS", name="Sample Sanhita", file="x.pdf", unit="section", aliases=["sample sanhita"]
)
COI = ActConfig(
    code="COI", name="Constitution of India", file="y.pdf", unit="article", aliases=["constitution"]
)
IPC = ActConfig(
    code="IPC",
    name="Indian Penal Code, 1860",
    file="z.pdf",
    aliases=["indian penal code", "penal code"],
    replaced_by="BNS",
)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (stands in for a real model)."""

    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class OverlapReranker:
    """Scores by token overlap; returns a negative score when nothing overlaps."""

    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) - 1.5 for p in passages]


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


@pytest.fixture
def corpus() -> CorpusConfig:
    return CorpusConfig(name="test", acts=[BNS, COI], legacy_acts=[IPC])


@pytest.fixture
def mappings() -> list[SectionMapping]:
    return [
        SectionMapping(
            old_act="IPC",
            old_section="302",
            new_act="BNS",
            new_section="4",
            subject="Punishment for murder",
            verified=False,
        ),
        SectionMapping(
            old_act="IPC",
            old_section="379",
            new_act="BNS",
            new_section="6(2)",
            subject="Punishment for theft",
            verified=False,
        ),
    ]


@pytest.fixture
def chunks():
    from legal_copilot.ingest.pdf_parser import normalize, strip_front_matter

    return chunk_act(strip_front_matter(normalize(SAMPLE_ACT)), BNS) + chunk_act(
        strip_front_matter(CONSTITUTION_SAMPLE), COI
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        retrieval=RetrievalSettings(bm25_top_k=10, dense_top_k=10, fused_top_k=8, final_top_k=3),
        reranker=RerankerSettings(enabled=True, min_score=0.0),
        generation=GenerationSettings(strict_citations=True),
    )


@pytest.fixture
def retriever(chunks, settings) -> HybridRetriever:
    emb = HashEmbedder()
    store = VectorStore(chunks, emb.embed_documents([f"{c.title}. {c.text}" for c in chunks]))
    return HybridRetriever(store, emb, settings.retrieval, OverlapReranker(), settings.reranker)


@pytest.fixture
def router(corpus, mappings) -> QueryRouter:
    return QueryRouter(corpus, mappings)
