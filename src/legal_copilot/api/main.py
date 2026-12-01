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
from legal_copilot.service import CopilotService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

# Tests may put a ready pipeline under "pipeline" before startup.
state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline: CopilotPipeline = state.get("pipeline") or build_pipeline()  # type: ignore[assignment]
    state["pipeline"] = pipeline
    state["service"] = CopilotService(pipeline)
    yield
    state.clear()


app = FastAPI(
    title="Indian Legal Copilot",
    version=__version__,
    description="Grounded answers over BNS / BNSS / BSA / Constitution, IPC→BNS conversion, "
    "old-vs-new comparison and offence classification.",
    lifespan=lifespan,
)


def svc() -> CopilotService:
    service = state.get("service")
    if service is None:
        raise HTTPException(503, "Service not ready")
    return service  # type: ignore[return-value]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    include_retrieved: bool = False


class ConvertRequest(BaseModel):
    text: str = Field(min_length=3, max_length=50_000)


@app.get("/health")
def health() -> dict:
    service = state.get("service")
    return {
        "status": "ok" if service else "loading",
        "version": __version__,
        **(service.stats() if service else {}),  # type: ignore[union-attr]
    }


@app.post("/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    answer = svc().ask(req.question)
    if not req.include_retrieved:
        answer.retrieved = []
    return answer


@app.get("/sections/{act_code}/{number}")
def get_section(act_code: str, number: str) -> dict:
    sec = svc().section(act_code, number)
    if sec is None:
        raise HTTPException(404, f"{act_code.upper()} {number} not found in index")
    return sec


@app.post("/convert")
def convert(req: ConvertRequest) -> dict:
    """Find IPC/CrPC/Evidence Act references in a document and map them to the new codes."""
    return svc().convert(req.text)


@app.get("/compare/{old_act}/{old_number}")
def compare(
    old_act: str, old_number: str, new_act: str | None = None, new_number: str | None = None
) -> dict:
    """Word-level diff of an old provision and its replacement (via the mapping table, or
    explicit new_act/new_number query parameters)."""
    res = svc().compare(old_act, old_number, new_act, new_number)
    if res is None:
        raise HTTPException(404, "One of the sections, or the mapping, is not available")
    return res


@app.get("/offences/{number}")
def offence(number: str) -> list[dict]:
    """Official classification of a BNS offence (BNSS First Schedule)."""
    cards = svc().offence(number)
    if not cards:
        raise HTTPException(404, f"No classification found for BNS {number}")
    return cards
