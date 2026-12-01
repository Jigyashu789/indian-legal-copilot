"""Closed-book baseline: ask a general LLM the same questions with NO retrieval.

This answers "why not just ask ChatGPT/Gemini/Claude?" with numbers: how often does a general
model cite the right section, an outdated IPC/CrPC section, or a section that doesn't exist?
"""

from __future__ import annotations

import re

from legal_copilot.generation.llm import LLMClient

CLOSED_BOOK_SYSTEM = """You are an expert on Indian law. Answer the question concisely.
Cite every statutory provision you rely on in square brackets using these codes:
BNS (Bharatiya Nyaya Sanhita), BNSS (Bharatiya Nagarik Suraksha Sanhita),
BSA (Bharatiya Sakshya Adhiniyam), COI (Constitution), IPC, CRPC, IEA.
Format: [BNS s.103] or [COI art.21]. If you don't know, say so."""

_LOOSE_KEY = re.compile(
    r"\b(BNSS|BNS|BSA|COI|IPC|CRPC|CR\.?P\.?C\.?|IEA)\s*(?:s\.|sec(?:tion)?\.?|art(?:icle)?\.?)?\s*"
    r"(\d{1,3}[A-Z]{0,2})\b",
    re.I,
)


def extract_loose_citations(text: str) -> list[str]:
    """Closed-book models don't follow the format perfectly; accept common variants.

    'Section 103 of BNS' is not caught here on purpose (too ambiguous); the system prompt asks
    for bracketed keys, and the metric is about cited keys.
    """
    keys: dict[str, None] = {}
    for m in _LOOSE_KEY.finditer(text):
        code = re.sub(r"[^A-Z]", "", m.group(1).upper())
        code = "CRPC" if code.startswith("CRPC") else code
        abbr = "art" if code == "COI" else "s"
        keys.setdefault(f"{code} {abbr}.{m.group(2).upper()}", None)
    return list(keys)


LEGACY_CODES = {"IPC", "CRPC", "IEA"}


def classify_citations(cited: list[str], expected: list[str], indexed: set[str]) -> dict:
    """Bucket each citation: correct / outdated (repealed code) / nonexistent / other."""
    exp = set(expected)
    out = {"correct": 0, "outdated": 0, "nonexistent": 0, "other": 0}
    for key in cited:
        code = key.split()[0]
        if key in exp:
            out["correct"] += 1
        elif code in LEGACY_CODES:
            out["outdated"] += 1
        elif key not in indexed:
            out["nonexistent"] += 1
        else:
            out["other"] += 1
    return out


def ask_closed_book(llm: LLMClient, question: str) -> str:
    return llm.complete(CLOSED_BOOK_SYSTEM, question)
