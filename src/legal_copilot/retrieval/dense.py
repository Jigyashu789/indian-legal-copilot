"""Dense retrieval: embedder interface + a small persisted vector store.

The corpus is a few thousand chunks, so exact cosine search in NumPy is fast
(<5 ms) and avoids running a vector database. The store interface is narrow, so it
can be swapped for Qdrant/pgvector later without touching the pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from legal_copilot.models import Chunk


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers; model is loaded lazily on first use."""

    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode(self.query_prefix + text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)


class VectorStore:
    """Chunks + L2-normalised embeddings, persisted as JSONL + .npy."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.embeddings @ query_vec
        k = min(k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def save(self, directory: str | Path, meta: dict | None = None) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")
        np.save(d / "embeddings.npy", self.embeddings)
        (d / "meta.json").write_text(json.dumps(meta or {}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        d = Path(directory)
        if not (d / "chunks.jsonl").exists():
            raise FileNotFoundError(
                f"No index at {d}. Build it first: python -m legal_copilot.ingest.build_index"
            )
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
        return cls(chunks, np.load(d / "embeddings.npy"))
