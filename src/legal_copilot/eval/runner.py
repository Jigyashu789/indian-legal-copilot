"""Run the eval set and produce metrics + a Markdown report.

Modes
  retrieval     Retrieval and refusal decision only. No LLM calls: free and fast. Used in CI.
  rag           Full pipeline (+ optional LLM-as-judge).
  closed-book   General LLM(s) with no retrieval (the "why not ChatGPT?" baseline).
  compare       rag + every closed-book baseline, side by side.
  ablation      retrieval mode across bm25 / dense / hybrid / +rerank / +router.

    python -m legal_copilot.eval.runner --mode retrieval --fail-under config/eval_thresholds.yaml
    python -m legal_copilot.eval.runner --mode compare --judge --limit 60
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from legal_copilot.eval import metrics as M
from legal_copilot.eval.closed_book import (
    ask_closed_book,
    classify_citations,
    extract_loose_citations,
)
from legal_copilot.eval.dataset import EvalItem, load_dataset
from legal_copilot.eval.judge import LLMJudge
from legal_copilot.generation.llm import LLMClient
from legal_copilot.generation.prompts import format_context
from legal_copilot.models import AnswerStatus
from legal_copilot.pipeline import CopilotPipeline

logger = logging.getLogger(__name__)
KS = (1, 3, 5)


class ItemResult(BaseModel):
    id: str
    category: str
    question: str
    should_refuse: bool
    expected: list[str]
    system: str  # "copilot" | "copilot-retrieval" | "closed-book:<name>"
    refused: bool
    retrieved: list[str] = Field(default_factory=list)
    pinned: bool = False
    best_rerank_score: float | None = None
    answer: str = ""
    cited: list[str] = Field(default_factory=list)
    invalid_cited: list[str] = Field(default_factory=list)
    citation_buckets: dict[str, int] = Field(default_factory=dict)
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    faithfulness: float | None = None
    correctness: float | None = None
    judge_reason: str = ""


# --------------------------------------------------------------------------- runners


def run_retrieval(pipeline: CopilotPipeline, item: EvalItem, use_router: bool = True) -> ItemResult:
    t0 = time.perf_counter()
    question = pipeline.prepare_query(item.question) if hasattr(pipeline, "prepare_query") else None
    query = question.search_query if question else item.question
    pinned = pipeline.router.route(item.question).pinned if use_router else []
    res = pipeline.retriever.retrieve(query, pinned=pinned)
    return ItemResult(
        id=item.id,
        category=item.category,
        question=item.question,
        should_refuse=item.should_refuse,
        expected=item.expected_citations,
        system="copilot-retrieval",
        refused=not res.sufficient,
        retrieved=M.dedupe(rc.chunk.citation_key for rc in res.chunks),
        pinned=any(rc.pinned for rc in res.chunks),
        best_rerank_score=res.best_rerank_score,
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def run_rag(pipeline: CopilotPipeline, item: EvalItem, judge: LLMJudge | None = None) -> ItemResult:
    ans = pipeline.ask(item.question)
    refused = ans.status == AnswerStatus.REFUSED
    r = ItemResult(
        id=item.id,
        category=item.category,
        question=item.question,
        should_refuse=item.should_refuse,
        expected=item.expected_citations,
        system="copilot",
        refused=refused,
        retrieved=M.dedupe(rc.chunk.citation_key for rc in ans.retrieved),
        pinned=any(rc.pinned for rc in ans.retrieved),
        answer=ans.answer,
        cited=[c.key for c in ans.citations],
        invalid_cited=ans.invalid_citations,
        latency_ms=ans.latency_ms.get("total"),
        prompt_tokens=ans.usage.get("prompt_tokens", 0),
        completion_tokens=ans.usage.get("completion_tokens", 0),
    )
    if judge and not refused:
        s = judge.score(
            item.question, format_context(ans.retrieved), ans.answer, item.reference_answer
        )
        r.faithfulness, r.correctness, r.judge_reason = s.faithfulness, s.correctness, s.reason
    return r


_REFUSAL_HINTS = (
    "i don't know",
    "i do not know",
    "not sure",
    "cannot answer",
    "can't answer",
    "no information",
    "outside",
    "not able to",
)


def run_closed_book(
    name: str, llm: LLMClient, item: EvalItem, indexed: set[str], judge: LLMJudge | None = None
) -> ItemResult:
    t0 = time.perf_counter()
    answer = ask_closed_book(llm, item.question)
    latency = (time.perf_counter() - t0) * 1000
    cited = extract_loose_citations(answer)
    usage = getattr(llm, "last_usage", None) or {}
    refused = not cited and any(h in answer.lower() for h in _REFUSAL_HINTS)
    r = ItemResult(
        id=item.id,
        category=item.category,
        question=item.question,
        should_refuse=item.should_refuse,
        expected=item.expected_citations,
        system=f"closed-book:{name}",
        refused=refused,
        answer=answer,
        cited=cited,
        citation_buckets=classify_citations(cited, item.expected_citations, indexed),
        latency_ms=latency,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )
    if judge and not refused and item.reference_answer:
        # No context exists for closed-book; judge correctness against the reference only.
        s = judge.score(item.question, "(none — closed-book answer)", answer, item.reference_answer)
        r.correctness, r.judge_reason = s.correctness, s.reason
    return r


# --------------------------------------------------------------------------- summary


def summarize(
    results: list[ItemResult], input_cost_per_1m: float = 0.0, output_cost_per_1m: float = 0.0
) -> dict:
    def block(rs: list[ItemResult]) -> dict:
        out: dict = {"n": len(rs)}
        answerable = [r for r in rs if not r.should_refuse and r.expected]
        with_retrieval = [r for r in answerable if r.retrieved]
        if with_retrieval:
            for k in KS:
                out[f"hit@{k}"] = M.mean(
                    M.hit_at_k(r.expected, r.retrieved, k) for r in with_retrieval
                )
            out["mrr"] = M.mean(M.reciprocal_rank(r.expected, r.retrieved) for r in with_retrieval)
        out.update(M.refusal_metrics([r.should_refuse for r in rs], [r.refused for r in rs]))
        answered = [r for r in answerable if not r.refused]
        if answerable and any(r.answer for r in rs):
            out["answer_rate"] = len(answered) / len(answerable)
            # Strict: correct source cited, counting refusals as misses.
            out["correct_citation_rate"] = M.mean(
                float(bool(set(r.cited) & set(r.expected))) for r in answerable
            )
        total_cites = sum(len(r.cited) + len(r.invalid_cited) for r in rs)
        if total_cites:
            out["citation_precision"] = sum(len(r.cited) for r in rs) / total_cites
        buckets: dict[str, int] = defaultdict(int)
        for r in rs:
            for b, c in r.citation_buckets.items():
                buckets[b] += c
        if sum(buckets.values()):
            total = sum(buckets.values())
            out["outdated_citation_share"] = buckets["outdated"] / total
            out["nonexistent_citation_share"] = buckets["nonexistent"] / total
        for f in ("faithfulness", "correctness"):
            v = M.mean(getattr(r, f) for r in rs)
            if v is not None:
                out[f] = v
        lat = [r.latency_ms for r in rs]
        out["latency_p50_ms"] = M.percentile(lat, 50)
        out["latency_p95_ms"] = M.percentile(lat, 95)
        pt = sum(r.prompt_tokens for r in rs)
        ct = sum(r.completion_tokens for r in rs)
        if pt or ct:
            out["avg_tokens"] = (pt + ct) / len(rs)
            out["cost_per_query_usd"] = (
                (pt * input_cost_per_1m + ct * output_cost_per_1m) / 1e6 / len(rs)
            )
        return {k: v for k, v in out.items() if v is not None}

    by_cat: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    return {"overall": block(results), "by_category": {c: block(v) for c, v in by_cat.items()}}


# --------------------------------------------------------------------------- report

_PCT = {
    "hit@1",
    "hit@3",
    "hit@5",
    "mrr",
    "refusal_recall",
    "unsafe_answer_rate",
    "false_refusal_rate",
    "refusal_balanced_accuracy",
    "answer_rate",
    "correct_citation_rate",
    "citation_precision",
    "outdated_citation_share",
    "nonexistent_citation_share",
    "faithfulness",
    "correctness",
}
_ORDER = [
    "n",
    "hit@1",
    "hit@3",
    "hit@5",
    "mrr",
    "correct_citation_rate",
    "citation_precision",
    "outdated_citation_share",
    "nonexistent_citation_share",
    "faithfulness",
    "correctness",
    "answer_rate",
    "refusal_recall",
    "unsafe_answer_rate",
    "false_refusal_rate",
    "latency_p50_ms",
    "latency_p95_ms",
    "avg_tokens",
    "cost_per_query_usd",
]


def _fmt(key: str, v) -> str:
    if v is None:
        return "–"
    if key in _PCT:
        return f"{v:.1%}" if key != "mrr" else f"{v:.3f}"
    if key == "cost_per_query_usd":
        return f"${v:.5f}"
    if isinstance(v, float):
        return f"{v:.0f}"
    return str(v)


def render_table(summaries: dict[str, dict]) -> str:
    """Rows = metrics, columns = systems (overall block of each summary)."""
    names = list(summaries)
    keys = [k for k in _ORDER if any(k in s["overall"] for s in summaries.values())]
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        lines.append(
            f"| {k} | " + " | ".join(_fmt(k, summaries[n]["overall"].get(k)) for n in names) + " |"
        )
    return "\n".join(lines)


def render_report(summaries: dict[str, dict], meta: dict) -> str:
    parts = [
        "# Evaluation report",
        "",
        f"- Date: {meta.get('date')}",
        f"- Dataset: `{meta.get('dataset')}` ({meta.get('n_items')} items)",
        f"- Mode: {meta.get('mode')}",
        "",
        "## Overall",
        "",
        render_table(summaries),
        "",
    ]
    for name, s in summaries.items():
        parts += [f"## By category: {name}", ""]
        parts.append(render_table({c: {"overall": b} for c, b in s["by_category"].items()}))
        parts.append("")
    return "\n".join(parts)


# --------------------------------------------------------------------------- thresholds


def check_thresholds(overall: dict, spec: dict) -> list[str]:
    failures = []
    for key, floor in (spec.get("min") or {}).items():
        v = overall.get(key)
        if v is None or v < floor:
            failures.append(f"{key}={v} < min {floor}")
    for key, ceil in (spec.get("max") or {}).items():
        v = overall.get(key)
        if v is not None and v > ceil:
            failures.append(f"{key}={v} > max {ceil}")
    return failures


# --------------------------------------------------------------------------- CLI


def _write(out_dir: Path, results: dict[str, list[ItemResult]], summaries: dict, meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for rs in results.values():
            for r in rs:
                f.write(r.model_dump_json() + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "summaries": summaries}, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_report(summaries, meta), encoding="utf-8")
    logger.info("Wrote %s", out_dir / "report.md")


def main(argv: list[str] | None = None) -> int:
    from legal_copilot.config import LLMSettings, load_settings
    from legal_copilot.generation.llm import OpenAICompatibleClient
    from legal_copilot.pipeline import build_pipeline

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--mode",
        default="retrieval",
        choices=["retrieval", "rag", "closed-book", "compare", "ablation"],
    )
    p.add_argument("--dataset", default="eval/dataset.jsonl")
    p.add_argument("--out", default=None, help="default: eval/results/<timestamp>-<mode>")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N items")
    p.add_argument("--judge", action="store_true", help="LLM-as-judge (uses API quota)")
    p.add_argument("--fail-under", default=None, help="thresholds YAML; exit 1 on failure")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = load_settings()
    items = load_dataset(settings.path(args.dataset))[: args.limit]
    needs_llm = args.mode in ("rag", "compare")
    pipeline = build_pipeline(settings, with_llm=needs_llm)
    indexed = {c.citation_key for c in pipeline.retriever.store.chunks}

    judge = None
    if args.judge:
        jl = settings.llm.model_copy()
        if settings.eval.judge_model:
            jl.model = settings.eval.judge_model
        judge = LLMJudge(OpenAICompatibleClient(jl))

    def baselines() -> dict[str, LLMClient]:
        specs = settings.eval.baselines or [
            {"name": settings.llm.model, "model": settings.llm.model}
        ]
        out = {}
        for spec in specs:
            ls = LLMSettings(**{**settings.llm.model_dump(), **spec})
            out[spec["name"]] = OpenAICompatibleClient(ls)
        return out

    results: dict[str, list[ItemResult]] = {}
    if args.mode == "retrieval":
        results["copilot (retrieval)"] = [run_retrieval(pipeline, it) for it in items]
    elif args.mode == "ablation":
        r = pipeline.retriever
        base_mode, base_rerank = r.settings.mode, r.reranker_settings.enabled
        configs = [
            ("bm25", "bm25", False, False),
            ("dense", "dense", False, False),
            ("hybrid (RRF)", "hybrid", False, False),
            ("+ rerank", "hybrid", True, False),
            ("+ router", "hybrid", True, True),
        ]
        for name, mode, rerank, router in configs:
            r.settings.mode = mode
            r.reranker_settings.enabled = rerank and r.reranker is not None
            results[name] = [run_retrieval(pipeline, it, use_router=router) for it in items]
        r.settings.mode, r.reranker_settings.enabled = base_mode, base_rerank
    if args.mode in ("rag", "compare"):
        results["copilot (RAG)"] = [run_rag(pipeline, it, judge) for it in items]
    if args.mode in ("closed-book", "compare"):
        for name, llm in baselines().items():
            results[f"closed-book: {name}"] = [
                run_closed_book(name, llm, it, indexed, judge) for it in items
            ]

    ev = settings.eval
    summaries = {
        name: summarize(rs, ev.input_cost_per_1m, ev.output_cost_per_1m)
        for name, rs in results.items()
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = settings.path(args.out or f"eval/results/{stamp}-{args.mode}")
    meta = {"date": stamp, "dataset": args.dataset, "n_items": len(items), "mode": args.mode}
    _write(out_dir, results, summaries, meta)
    print(render_table(summaries))

    if args.fail_under:
        spec = yaml.safe_load(Path(settings.path(args.fail_under)).read_text()) or {}
        section = spec.get("retrieval" if args.mode in ("retrieval", "ablation") else "rag", {})
        first = next(iter(summaries.values()))["overall"]
        if args.mode == "ablation":
            first = summaries[list(summaries)[-1]]["overall"]
        failures = check_thresholds(first, section)
        if failures:
            print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(failures))
            return 1
        print("\nQuality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
