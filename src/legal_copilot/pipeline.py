"""End-to-end question answering: route → retrieve → generate → verify citations."""

from __future__ import annotations

import logging
import time

from legal_copilot.config import Settings, load_corpus, load_settings
from legal_copilot.generation.citations import validate_citations
from legal_copilot.generation.llm import LLMClient
from legal_copilot.generation.prompts import INSUFFICIENT, SYSTEM_PROMPT, build_user_prompt
from legal_copilot.models import Answer, AnswerStatus
from legal_copilot.retrieval.hybrid import HybridRetriever
from legal_copilot.retrieval.router import QueryRouter

logger = logging.getLogger(__name__)

REFUSAL_TEXT = (
    "I couldn't find provisions in the indexed statutes that answer this reliably, "
    "so I won't guess. Try naming the act or section, or rephrasing the question."
)


class CopilotPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        router: QueryRouter,
        llm: LLMClient,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.router = router
        self.llm = llm
        self.settings = settings

    def ask(self, question: str) -> Answer:
        question = question.strip()
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        route = self.router.route(question)
        result = self.retriever.retrieve(question, pinned=route.pinned)
        timings["retrieval"] = (time.perf_counter() - t0) * 1000

        def refuse() -> Answer:
            timings["total"] = (time.perf_counter() - t0) * 1000
            return Answer(
                question=question,
                answer=REFUSAL_TEXT,
                status=AnswerStatus.REFUSED,
                mappings=route.mappings,
                retrieved=result.chunks,
                latency_ms=timings,
            )

        if not result.sufficient or not result.chunks:
            return refuse()

        t1 = time.perf_counter()
        raw = self.llm.complete(
            SYSTEM_PROMPT, build_user_prompt(question, result.chunks, route.mappings)
        )
        timings["generation"] = (time.perf_counter() - t1) * 1000
        usage = dict(getattr(self.llm, "last_usage", None) or {})

        if INSUFFICIENT in raw:
            ans = refuse()
            ans.usage = usage
            return ans

        report = validate_citations(raw, result.chunks)
        status = AnswerStatus.ANSWERED
        if not report.valid:
            if self.settings.generation.strict_citations:
                logger.info("Refusing: answer had no valid citations (invalid=%s)", report.invalid)
                ans = refuse()
                ans.usage = usage
                return ans
            status = AnswerStatus.UNGROUNDED

        timings["total"] = (time.perf_counter() - t0) * 1000
        return Answer(
            question=question,
            answer=raw.strip(),
            status=status,
            citations=report.valid,
            invalid_citations=report.invalid,
            mappings=route.mappings,
            retrieved=result.chunks,
            latency_ms=timings,
            usage=usage,
        )


class NullLLM:
    """Placeholder for retrieval-only runs (no API key needed)."""

    last_usage: dict[str, int] = {}

    def complete(self, system: str, user: str) -> str:
        raise RuntimeError("LLM disabled (built with with_llm=False)")


def build_pipeline(settings: Settings | None = None, with_llm: bool = True) -> CopilotPipeline:
    """Wire up the production pipeline (loads models; call once at startup)."""
    from legal_copilot.generation.llm import OpenAICompatibleClient
    from legal_copilot.retrieval.dense import SentenceTransformerEmbedder, VectorStore
    from legal_copilot.retrieval.reranker import CrossEncoderReranker
    from legal_copilot.retrieval.router import load_mappings

    settings = settings or load_settings()
    corpus = load_corpus(settings.corpus)
    store = VectorStore.load(settings.path(settings.index_dir) / corpus.name)
    embedder = SentenceTransformerEmbedder(
        settings.embedding.model, settings.embedding.query_prefix, settings.embedding.batch_size
    )
    reranker = CrossEncoderReranker(settings.reranker.model) if settings.reranker.enabled else None
    retriever = HybridRetriever(store, embedder, settings.retrieval, reranker, settings.reranker)
    mapping_path = settings.path(corpus.mapping_file) if corpus.mapping_file else None
    router = QueryRouter(corpus, load_mappings(mapping_path))
    llm = OpenAICompatibleClient(settings.llm) if with_llm else NullLLM()
    return CopilotPipeline(retriever, router, llm, settings)
