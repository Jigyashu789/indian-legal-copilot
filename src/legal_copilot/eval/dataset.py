"""Eval dataset format (JSONL, one item per line)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["semantic", "direct_lookup", "legacy_mapping", "out_of_scope", "manual"]


class EvalItem(BaseModel):
    id: str
    question: str
    category: Category
    # Any of these keys counts as a correct source, e.g. ["BNS s.103"].
    expected_citations: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    should_refuse: bool = False
    source: str = "manual"  # llm_generated | template | mapping | manual
    reviewed: bool = False  # flip to true after a human has checked the item


def load_dataset(path: str | Path) -> list[EvalItem]:
    with open(path, encoding="utf-8") as f:
        return [EvalItem.model_validate_json(line) for line in f if line.strip()]


def save_dataset(items: list[EvalItem], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")
