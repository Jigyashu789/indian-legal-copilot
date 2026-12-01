"""REST API.

uvicorn legal_copilot.api.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from legal_copilot import __version__
from legal_copilot.models import Answer
from legal_copilot.pipeline import CopilotPipeline, build_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

state: dict[str, CopilotPipeline] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "pipeline" not in state:  # tests may inject a pipeline beforehand
        state["pipeline"] = build_pipeline()
    yield
    state.clear()


app = FastAPI(title="Indian Legal Copilot", version=__version__, lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    include_retrieved: bool = False


@app.get("/health")
def health() -> dict:
    pipeline = state.get("pipeline")
    return {
        "status": "ok" if pipeline else "loading",
        "version": __version__,
        "chunks_indexed": len(pipeline.retriever.store.chunks) if pipeline else 0,
    }


@app.post("/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready")
    answer = pipeline.ask(req.question)
    if not req.include_retrieved:
        answer.retrieved = []
    return answer


@app.get("/sections/{act_code}/{number}")
def get_section(act_code: str, number: str) -> dict:
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready")
    parts = [
        c
        for c in pipeline.retriever.store.chunks
        if c.act_code == act_code.upper() and c.number == number.upper()
    ]
    if not parts:
        raise HTTPException(404, f"{act_code.upper()} {number} not found in index")
    first = parts[0]
    return {
        "act": first.act_name,
        "number": first.number,
        "title": first.title,
        "chapter": first.chapter,
        "text": "\n".join(p.text for p in sorted(parts, key=lambda p: p.part)),
    }
