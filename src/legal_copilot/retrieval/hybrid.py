"""Hybrid retrieval: BM25 + dense → RRF → cross-encoder rerank, with pinned references."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from legal_copilot.config import RerankerSettings, RetrievalSettings
from legal_copilot.models import RetrievedChunk
from legal_copilot.retrieval.bm25 import BM25
from legal_copilot.retrieval.dense import Embedder, VectorStore
from legal_copilot.retrieval.fusion import reciprocal_rank_fusion
from legal_copilot.retrieval.reranker import Reranker
from legal_copilot.retrieval.router import StatuteRef

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    best_rerank_score: float | None
    sufficient: bool  # False → not enough evidence; the pipeline should refuse


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        settings: RetrievalSettings,
        reranker: Reranker | None = None,
        reranker_settings: RerankerSettings | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self.reranker = reranker
        self.reranker_settings = reranker_settings or RerankerSettings(enabled=reranker is not None)
        self.bm25 = BM25([self._lexical_text(i) for i in range(len(store.chunks))])
        self._by_ref: dict[tuple[str, str], list[int]] = {}
        for i, c in enumerate(store.chunks):
            self._by_ref.setdefault((c.act_code, c.number), []).append(i)

    def _lexical_text(self, i: int) -> str:
        c = self.store.chunks[i]
        return f"{c.act_code} {c.unit} {c.number} {c.title}. {c.text}"

    def _passage(self, i: int) -> str:
        c = self.store.chunks[i]
        return f"{c.act_name}, {c.unit} {c.number} – {c.title}. {c.text}"

    def has(self, ref: StatuteRef) -> bool:
        return (ref.act_code, ref.number) in self._by_ref

    def retrieve(self, query: str, pinned: list[StatuteRef] | None = None) -> RetrievalResult:
        s = self.settings
        pinned_ids: list[int] = []
        for ref in pinned or []:
            pinned_ids.extend(self._by_ref.get((ref.act_code, ref.number), []))
        pinned_set = set(pinned_ids)

        # mode lets the eval harness run ablations: bm25-only, dense-only, hybrid.
        bm25_hits = self.bm25.top_k(query, s.bm25_top_k) if s.mode != "dense" else []
        dense_hits = (
            self.store.search(self.embedder.embed_query(query), s.dense_top_k)
            if s.mode != "bm25"
            else []
        )
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25_hits, start=1)}
        dense_rank = {i: r for r, (i, _) in enumerate(dense_hits, start=1)}

        rankings = [[i for i, _ in hits] for hits in (bm25_hits, dense_hits) if hits]
        fused = reciprocal_rank_fusion(rankings, k=s.rrf_k)
        candidates = [(i, sc) for i, sc in fused if i not in pinned_set][: s.fused_top_k]

        rerank_scores: dict[int, float] = {}
        use_reranker = self.reranker is not None and self.reranker_settings.enabled
        if use_reranker and candidates:
            ids = [i for i, _ in candidates]
            scores = self.reranker.score(query, [self._passage(i) for i in ids])
            rerank_scores = dict(zip(ids, scores, strict=True))
            candidates = sorted(candidates, key=lambda x: rerank_scores[x[0]], reverse=True)

        best = max(rerank_scores.values()) if rerank_scores else None
        sufficient = bool(pinned_ids) or (
            bool(candidates) and (best is None or best >= self.reranker_settings.min_score)
        )

        def make(i: int, score: float, is_pinned: bool) -> RetrievedChunk:
            return RetrievedChunk(
                chunk=self.store.chunks[i],
                score=score,
                bm25_rank=bm25_rank.get(i),
                dense_rank=dense_rank.get(i),
                rerank_score=rerank_scores.get(i),
                pinned=is_pinned,
            )

        results = [make(i, 1.0, True) for i in pinned_ids]
        results += [
            make(i, rerank_scores.get(i, sc), False) for i, sc in candidates[: s.final_top_k]
        ]
        logger.debug(
            "retrieved %d chunks (pinned=%d, best=%s)", len(results), len(pinned_ids), best
        )
        return RetrievalResult(chunks=results, best_rerank_score=best, sufficient=sufficient)
