"""Pick the reranker refusal threshold from data instead of guessing.

Reads retrieval-mode results and sweeps candidate thresholds. Items with a pinned section
(explicit reference) never refuse, so they're excluded from the decision.

    python -m legal_copilot.eval.runner --mode retrieval --out eval/results/calib
    python -m legal_copilot.eval.calibrate eval/results/calib/results.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from legal_copilot.eval import metrics as M
from legal_copilot.eval.runner import ItemResult


def sweep(results: list[ItemResult], steps: int = 40) -> list[dict]:
    rows = [r for r in results if not r.pinned and r.best_rerank_score is not None]
    if not rows:
        return []
    scores = sorted(r.best_rerank_score for r in rows)
    lo, hi = scores[0], scores[-1]
    candidates = sorted({round(lo + (hi - lo) * i / steps, 3) for i in range(steps + 1)})
    table = []
    for t in candidates:
        refused = [r.best_rerank_score < t for r in rows]
        m = M.refusal_metrics([r.should_refuse for r in rows], refused)
        m["threshold"] = t
        table.append(m)
    return table


def best_threshold(table: list[dict], max_false_refusal: float = 0.10) -> dict | None:
    """Highest balanced accuracy, subject to refusing at most `max_false_refusal` of
    answerable questions (a copilot that refuses everything is safe but useless)."""
    ok = [r for r in table if r.get("false_refusal_rate", 0.0) <= max_false_refusal]
    pool = ok or table
    if not pool:
        return None
    return max(pool, key=lambda r: (r.get("refusal_balanced_accuracy", 0), -r["threshold"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("--max-false-refusal", type=float, default=0.10)
    args = p.parse_args()
    lines = Path(args.results).read_text(encoding="utf-8").splitlines()
    results = [ItemResult.model_validate_json(x) for x in lines if x.strip()]
    results = [r for r in results if r.system == "copilot-retrieval"]
    table = sweep(results)
    if not table:
        raise SystemExit("No rerank scores found. Run --mode retrieval with the reranker on.")
    print("| threshold | refusal recall | false refusal | balanced acc |\n|---|---|---|---|")
    for r in table:
        print(
            f"| {r['threshold']:.2f} | {r.get('refusal_recall', 0):.1%} | "
            f"{r.get('false_refusal_rate', 0):.1%} | {r.get('refusal_balanced_accuracy', 0):.1%} |"
        )
    best = best_threshold(table, args.max_false_refusal)
    print(
        f"\nRecommended reranker.min_score: {best['threshold']:.2f}  "
        f"(set it in config/settings.yaml)"
    )


if __name__ == "__main__":
    main()
