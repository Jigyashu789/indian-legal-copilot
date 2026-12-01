"""Build the eval set from the index so every label is correct by construction.

Four sources:
  semantic        An LLM reads ONE section and writes a question it answers, without naming
                  the section. Expected source = that section. Tests real retrieval.
  direct_lookup   Template questions naming a section ("What does section 64 of the BNS
                  provide?"). Tests the router and exact lookup.
  legacy_mapping  "IPC 302 has been replaced by which provision?" from the mapping CSV.
  out_of_scope    Hand-written questions the corpus cannot answer (eval/out_of_scope.jsonl).
                  Tests refusal.

    python -m legal_copilot.eval.generate --n-semantic 100 --n-direct 25
"""

from __future__ import annotations

import argparse
import logging
import random
import re
from collections import defaultdict

from legal_copilot.eval.dataset import EvalItem, load_dataset, save_dataset
from legal_copilot.eval.jsonutil import parse_json_object
from legal_copilot.generation.llm import LLMClient
from legal_copilot.models import Chunk, SectionMapping

logger = logging.getLogger(__name__)

GEN_SYSTEM = "You write evaluation questions for a legal question-answering system."

GEN_PROMPT = """Read this provision of Indian law.

{act_name}, {unit} {number}: {title}
{text}

Write ONE question that a law student or an ordinary citizen might ask, which this provision \
answers directly. Rules:
- Do NOT mention the {unit} number or the name of the Act; describe the situation instead.
- The answer must be fully contained in the provision above.
- Then write a 1-3 sentence reference answer using only the provision.

Reply with JSON only: {{"question": "...", "answer": "..."}}"""

# A generated question that leaks the section number makes retrieval trivially easy.
_LEAK = re.compile(r"\b(section|article|sec\.|s\.)\s*\d|\b\d{1,3}[A-Z]?\s*(of|under)\b", re.I)


def _sample_by_act(chunks: list[Chunk], n: int, rng: random.Random) -> list[Chunk]:
    """Spread the sample across acts (round-robin) so one big act doesn't dominate."""
    by_act: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if c.part == 0 and len(c.text) >= 200:  # skip stubs like "Omitted."
            by_act[c.act_code].append(c)
    for lst in by_act.values():
        rng.shuffle(lst)
    picked: list[Chunk] = []
    while len(picked) < n and any(by_act.values()):
        for code in sorted(by_act):
            if by_act[code] and len(picked) < n:
                picked.append(by_act[code].pop())
    return picked


def semantic_items(
    chunks: list[Chunk], llm: LLMClient, n: int, rng: random.Random
) -> list[EvalItem]:
    items: list[EvalItem] = []
    for c in _sample_by_act(chunks, n * 2, rng):  # oversample; some get filtered
        if len(items) >= n:
            break
        reply = llm.complete(
            GEN_SYSTEM,
            GEN_PROMPT.format(
                act_name=c.act_name, unit=c.unit, number=c.number, title=c.title, text=c.text
            ),
        )
        obj = parse_json_object(reply) or {}
        q, a = str(obj.get("question", "")).strip(), str(obj.get("answer", "")).strip()
        if len(q) < 15 or _LEAK.search(q) or c.act_name.lower() in q.lower():
            logger.debug("dropped generated question for %s: %r", c.citation_key, q)
            continue
        items.append(
            EvalItem(
                id="",
                question=q,
                category="semantic",
                expected_citations=[c.citation_key],
                reference_answer=a or None,
                source="llm_generated",
            )
        )
    return items


def direct_lookup_items(chunks: list[Chunk], n: int, rng: random.Random) -> list[EvalItem]:
    templates = [
        "What does {unit} {number} of the {act} provide?",
        "Explain {act_code} {unit} {number}.",
        "What is covered under {unit} {number} of the {act}?",
    ]
    items = []
    for c in _sample_by_act(chunks, n, rng):
        t = rng.choice(templates)
        q = t.format(unit=c.unit, number=c.number, act=c.act_name, act_code=c.act_code)
        items.append(
            EvalItem(
                id="",
                question=q,
                category="direct_lookup",
                expected_citations=[c.citation_key],
                source="template",
            )
        )
    return items


def mapping_items(
    mappings: list[SectionMapping], indexed_keys: set[str], verified_only: bool = False
) -> list[EvalItem]:
    templates = [
        "{old_act} section {old} has been replaced by which provision, and what does it say?",
        "What is the new equivalent of {old_act} {old}?",
    ]
    items = []
    for i, m in enumerate(mappings):
        if verified_only and not m.verified:
            continue
        key = f"{m.new_act} s.{m.new_base_section}"
        if key not in indexed_keys:
            continue
        q = templates[i % len(templates)].format(old_act=m.old_act, old=m.old_section)
        items.append(
            EvalItem(
                id="",
                question=q,
                category="legacy_mapping",
                expected_citations=[key],
                reference_answer=f"{m.old_act} s.{m.old_section} corresponds to "
                f"{m.new_act} s.{m.new_section} ({m.subject}).",
                source="mapping",
                reviewed=m.verified,
            )
        )
    return items


def assign_ids_and_dedupe(items: list[EvalItem]) -> list[EvalItem]:
    seen: set[str] = set()
    counters: dict[str, int] = defaultdict(int)
    out = []
    for item in items:
        norm = re.sub(r"\W+", " ", item.question.lower()).strip()
        if norm in seen:
            continue
        seen.add(norm)
        counters[item.category] += 1
        out.append(item.model_copy(update={"id": f"{item.category}-{counters[item.category]:03d}"}))
    return out


def main() -> None:
    from legal_copilot.config import load_corpus, load_settings
    from legal_copilot.generation.llm import OpenAICompatibleClient
    from legal_copilot.retrieval.dense import VectorStore
    from legal_copilot.retrieval.router import load_mappings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-semantic", type=int, default=100)
    parser.add_argument("--n-direct", type=int, default=25)
    parser.add_argument("--out-of-scope", default="eval/out_of_scope.jsonl")
    parser.add_argument("--manual", default="eval/manual.jsonl", help="hand-written items")
    parser.add_argument("--no-llm", action="store_true", help="skip LLM-written questions")
    parser.add_argument("--out", default="eval/dataset.jsonl")
    parser.add_argument("--verified-mappings-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = load_settings()
    corpus = load_corpus(settings.corpus)
    store = VectorStore.load(settings.path(settings.index_dir) / corpus.name)
    rng = random.Random(args.seed)
    current_acts = {a.code for a in corpus.acts}  # don't ask about repealed codes
    chunks = [c for c in store.chunks if c.act_code in current_acts]

    items = []
    if not args.no_llm and args.n_semantic:
        llm = OpenAICompatibleClient(settings.llm)
        items += semantic_items(chunks, llm, args.n_semantic, rng)
    items += direct_lookup_items(chunks, args.n_direct, rng)
    mapping_path = settings.path(corpus.mapping_file) if corpus.mapping_file else None
    items += mapping_items(
        load_mappings(mapping_path),
        {c.citation_key for c in store.chunks},
        args.verified_mappings_only,
    )
    for extra in (args.manual, args.out_of_scope):
        path = settings.path(extra)
        if path.exists():
            items += load_dataset(path)

    items = assign_ids_and_dedupe(items)
    out = settings.path(args.out)
    save_dataset(items, out)
    counts: dict[str, int] = defaultdict(int)
    for it in items:
        counts[it.category] += 1
    logger.info("Wrote %d items to %s: %s", len(items), out, dict(counts))
    logger.info("Next: skim the file, fix or delete bad items, set reviewed=true.")


if __name__ == "__main__":
    main()
