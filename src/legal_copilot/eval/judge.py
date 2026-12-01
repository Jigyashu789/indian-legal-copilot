"""LLM-as-judge for faithfulness (grounded in the cited text?) and correctness (matches reference?).

Scores are 1-5 from the judge, normalised to 0-1. Use a different (ideally stronger) model than
the one being judged where possible, to limit self-preference bias.
"""

from __future__ import annotations

from dataclasses import dataclass

from legal_copilot.eval.jsonutil import parse_json_object
from legal_copilot.generation.llm import LLMClient

JUDGE_SYSTEM = "You are a strict evaluator of answers about Indian statutes. Reply with JSON only."

JUDGE_PROMPT = """Question:
{question}

Statute excerpts the answer was allowed to use:
{context}

Answer to evaluate:
{answer}

{reference_block}Score the answer:
- faithfulness (1-5): 5 = every claim is supported by the excerpts; 1 = mostly unsupported \
or contradicts them.
- correctness (1-5): 5 = fully matches the reference answer; 1 = wrong. Use null if no \
reference is given.

Reply exactly:
{{"faithfulness": <int>, "correctness": <int or null>, "reason": "<one sentence>"}}"""


@dataclass
class JudgeScore:
    faithfulness: float | None
    correctness: float | None
    reason: str


def _norm(v) -> float | None:
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return (min(max(v, 1), 5) - 1) / 4


class LLMJudge:
    def __init__(self, llm: LLMClient, max_context_chars: int = 6000) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars

    def score(
        self, question: str, context: str, answer: str, reference: str | None = None
    ) -> JudgeScore:
        ref = f"Reference answer:\n{reference}\n\n" if reference else ""
        reply = self.llm.complete(
            JUDGE_SYSTEM,
            JUDGE_PROMPT.format(
                question=question,
                context=context[: self.max_context_chars],
                answer=answer,
                reference_block=ref,
            ),
        )
        obj = parse_json_object(reply) or {}
        return JudgeScore(
            faithfulness=_norm(obj.get("faithfulness")),
            correctness=_norm(obj.get("correctness")) if reference else None,
            reason=str(obj.get("reason", ""))[:300],
        )
