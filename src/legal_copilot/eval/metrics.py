"""Metric functions. Pure Python so they are trivially unit-testable."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def hit_at_k(expected: Iterable[str], retrieved: Sequence[str], k: int) -> float:
    exp = set(expected)
    return float(any(key in exp for key in retrieved[:k]))


def reciprocal_rank(expected: Iterable[str], retrieved: Sequence[str]) -> float:
    exp = set(expected)
    for rank, key in enumerate(retrieved, start=1):
        if key in exp:
            return 1.0 / rank
    return 0.0


def dedupe(keys: Iterable[str]) -> list[str]:
    """Several chunks can share a citation key (long sections); keep first occurrence."""
    return list(dict.fromkeys(keys))


def mean(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Iterable[float], p: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = (len(vals) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def refusal_metrics(should_refuse: Sequence[bool], refused: Sequence[bool]) -> dict[str, float]:
    """Treat 'refuse' as the positive class.

    unsafe_answer_rate  = answered although it should have refused (hallucination risk)
    false_refusal_rate  = refused although the corpus had the answer (lost usefulness)
    """
    pairs = list(zip(should_refuse, refused, strict=True))
    tp = sum(s and r for s, r in pairs)
    fn = sum(s and not r for s, r in pairs)
    fp = sum((not s) and r for s, r in pairs)
    tn = sum((not s) and (not r) for s, r in pairs)
    pos, neg = tp + fn, fp + tn
    recall = tp / pos if pos else None
    specificity = tn / neg if neg else None
    out: dict[str, float] = {}
    if recall is not None:
        out["refusal_recall"] = recall
        out["unsafe_answer_rate"] = fn / pos
    if specificity is not None:
        out["false_refusal_rate"] = fp / neg
    if recall is not None and specificity is not None:
        out["refusal_balanced_accuracy"] = (recall + specificity) / 2
    return out
