"""Build the search index from the PDFs listed in a corpus config.

python -m legal_copilot.ingest.build_index            # uses config/settings.yaml
python -m legal_copilot.ingest.build_index --corpus config/corpora/india.yaml
"""

from __future__ import annotations

import argparse
import logging
import time

from legal_copilot.config import load_corpus, load_settings
from legal_copilot.features.offence_cards import OffenceCardIndex, extract_cards_from_pdf
from legal_copilot.ingest.chunker import chunk_act, unit_count
from legal_copilot.ingest.pdf_parser import load_act
from legal_copilot.models import Chunk
from legal_copilot.retrieval.dense import SentenceTransformerEmbedder, VectorStore

logger = logging.getLogger("build_index")


def collect_chunks(corpus_path: str, settings) -> tuple[list[Chunk], dict]:
    corpus = load_corpus(corpus_path)
    chunks: list[Chunk] = []
    stats: dict[str, dict] = {}
    for act in corpus.all_acts:
        pdf = settings.path(act.file)
        if not pdf.exists():
            logger.warning("SKIP %s: %s not found", act.code, pdf)
            continue
        text, as_on = load_act(pdf)
        act_chunks = chunk_act(text, act, as_on=as_on)
        n_units = unit_count(act_chunks)
        stats[act.code] = {"units": n_units, "chunks": len(act_chunks), "as_on": as_on}
        msg = f"{act.code}: {n_units} {act.unit}s, {len(act_chunks)} chunks"
        if act.expected_units:
            coverage = n_units / act.expected_units
            stats[act.code]["coverage"] = round(coverage, 3)
            msg += f" (expected {act.expected_units}, coverage {coverage:.0%})"
            if abs(1 - coverage) > 0.05:
                logger.warning("%s <- check parsing, coverage off by >5%%", msg)
            else:
                logger.info(msg)
        else:
            logger.info(msg)
        chunks.extend(act_chunks)
    return chunks, {"corpus": corpus.name, "acts": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--corpus", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = load_settings(args.settings)
    corpus_path = args.corpus or settings.corpus
    corpus = load_corpus(corpus_path)

    t0 = time.perf_counter()
    chunks, meta = collect_chunks(corpus_path, settings)
    if not chunks:
        raise SystemExit("No chunks produced. Did you put the PDFs in data/raw/? See README.")

    embedder = SentenceTransformerEmbedder(
        settings.embedding.model, settings.embedding.query_prefix, settings.embedding.batch_size
    )
    embeddings = embedder.embed_documents([f"{c.title}. {c.text}" for c in chunks])
    meta.update(
        embedding_model=settings.embedding.model,
        n_chunks=len(chunks),
        build_seconds=round(time.perf_counter() - t0, 1),
    )
    out = settings.path(settings.index_dir) / corpus.name
    sched = corpus.offence_schedule
    if sched and (src := corpus.act(sched.source_act)) and settings.path(src.file).exists():
        cards = OffenceCardIndex(extract_cards_from_pdf(settings.path(src.file)))
        out.mkdir(parents=True, exist_ok=True)
        cards.save(out / "offence_cards.jsonl")
        meta["offence_cards"] = len(cards)
        logger.info("Offence cards: %d rows from %s First Schedule", len(cards), src.code)
    VectorStore(chunks, embeddings).save(out, meta)
    logger.info("Saved %d chunks to %s in %.1fs", len(chunks), out, meta["build_seconds"])


if __name__ == "__main__":
    main()
