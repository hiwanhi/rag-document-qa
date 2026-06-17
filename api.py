"""FastAPI service: exposes RAG as a clean HTTP API for a client's team to integrate.

Run:
    uvicorn api:app --reload
Endpoints:
    GET  /health          health check
    POST /ask  {question} ask a question, returns answer + sources + token usage
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="RAG Document Q&A API",
    description="Retrieval-augmented Q&A over private documents (grounded + cost-controlled).",
    version="0.1.0",
)

# The engine is slow to load (it reads the index), so initialize it lazily as a
# singleton on the first request.
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from src.query import RagEngine

        _engine = RagEngine()
    return _engine


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="user question")


class Source(BaseModel):
    source: str
    chunk_index: int
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    tokens_used: dict


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        engine = get_engine()
        ans = engine.ask(req.question)
    except FileNotFoundError as err:
        # A missing index is a client-correctable error, so return 400
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err

    return AskResponse(
        question=ans.question,
        answer=ans.answer,
        sources=ans.sources,
        tokens_used=ans.tokens_used,
    )
