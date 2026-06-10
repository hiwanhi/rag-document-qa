"""FastAPI 服务：把 RAG 能力暴露成干净的 HTTP API，方便客户的团队接入。

启动：
    uvicorn api:app --reload
接口：
    GET  /health          健康检查
    POST /ask  {question} 提问，返回答案 + 来源 + token 用量
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="RAG Document Q&A API",
    description="基于私有文档的检索增强问答服务（防幻觉 + 成本可控）。",
    version="0.1.0",
)

# 引擎加载较慢（要读索引），用单例在首个请求时惰性初始化
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from src.query import RagEngine

        _engine = RagEngine()
    return _engine


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")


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
        # 索引未建立属于客户端可纠正的错误，返回 400
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err

    return AskResponse(
        question=ans.question,
        answer=ans.answer,
        sources=ans.sources,
        tokens_used=ans.tokens_used,
    )
