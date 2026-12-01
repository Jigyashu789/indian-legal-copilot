"""Hindi / Hinglish support.

Statutes are indexed in English. For a Hindi ("चोरी की सज़ा क्या है?") or Hinglish
("chori ki saza kya hai?") question we:
  1. detect the language (cheap heuristics, no model),
  2. ask the LLM to rewrite it as an English legal search query (cross-lingual query rewriting),
  3. retrieve with the English query, and
  4. answer in the user's language, keeping citation keys unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from legal_copilot.generation.llm import LLMClient

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[a-z]+")
# Function words and legal terms that are common in Romanised Hindi and rare in English.
_HINGLISH = frozenset(
    "kya hai hain ki ka ke ko mein me se kaise kitne kitni kitna nahi nahin agar toh kaun kab "
    "kyun karna karne kiya hota hoti hote chahiye milega milti mila saza sazaa jurmana kanoon "
    "kanun dhara giraftari zamanat jamanat adalat mukadma shikayat chori hatya dahej talaq "
    "kaid saal bhi aur ya liye wala wali".split()
)

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "hinglish": "Hinglish (Hindi written in Roman script, the way the user wrote it)",
}

REWRITE_SYSTEM = "You translate legal questions into concise English search queries."
REWRITE_PROMPT = """Rewrite this question as ONE concise English search query for Indian statutes \
(BNS, BNSS, BSA, Constitution). Use standard English legal terms (e.g. "chori" -> theft, \
"zamanat" -> bail, "dahej" -> dowry). Keep any section/article numbers and act names exactly.
Reply with the query only.

Question: {question}"""


def detect_language(text: str) -> str:
    deva = len(_DEVANAGARI.findall(text))
    latin = len(_LATIN.findall(text))
    if deva and deva >= latin:
        return "hi"
    words = _WORD.findall(text.lower())
    hits = sum(w in _HINGLISH for w in words)
    if words and hits >= 2 and hits / len(words) >= 0.2:
        return "hinglish"
    return "en"


@dataclass
class PreparedQuery:
    original: str
    search_query: str  # what retrieval uses (English)
    language: str  # en | hi | hinglish


def prepare_query(question: str, llm: LLMClient | None, enabled: bool = True) -> PreparedQuery:
    lang = detect_language(question)
    if lang == "en" or not enabled or llm is None:
        return PreparedQuery(question, question, lang)
    try:
        rewritten = llm.complete(REWRITE_SYSTEM, REWRITE_PROMPT.format(question=question))
    except Exception:  # no key / API down: fall back to the original text
        return PreparedQuery(question, question, lang)
    rewritten = rewritten.strip().strip('"').splitlines()[0] if rewritten.strip() else question
    return PreparedQuery(question, rewritten, lang)


def answer_language_instruction(lang: str) -> str:
    if lang == "en":
        return ""
    return (
        f"\nWrite the answer in {LANG_NAMES[lang]}. Keep citation keys like [BNS s.103] "
        "exactly as they are, in English."
    )
