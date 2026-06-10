"""问答：把问题向量化 -> 检索相关块 -> 拼 prompt -> 让模型「只基于资料」回答。

关键的「防幻觉」设计：
1. 系统提示强制模型只用提供的上下文，不知道就说不知道。
2. 返回引用来源，客户可核实答案出处。
3. 上下文按 max_context_chars 截断，控制成本。
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import settings
from .llm import LLMClient
from .vector_store import VectorStore

SYSTEM_PROMPT = (
    "You are a precise assistant that answers ONLY using the provided context. "
    "If the answer is not contained in the context, reply exactly: "
    "\"I don't have enough information in the provided documents to answer that.\" "
    "Cite the source filenames you used. Keep answers concise and factual."
)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]
    tokens_used: dict


class RagEngine:
    """加载一次索引，可重复提问（适合 CLI 交互与 API 复用）。"""

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.store = VectorStore.load(settings.index_path, settings.meta_path)

    def _build_context(self, hits: list[dict]) -> str:
        """把命中块拼成带来源标注的上下文，并控制总长度。"""
        parts: list[str] = []
        used = 0
        for h in hits:
            block = f"[Source: {h['source']}]\n{h['text']}\n"
            if used + len(block) > settings.max_context_chars:
                break  # 触达成本闸门，停止追加
            parts.append(block)
            used += len(block)
        return "\n---\n".join(parts)

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")

        query_vec = self.llm.embed([question])[0]
        hits = self.store.search(query_vec, settings.top_k)
        context = self._build_context(hits)

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the context above."
        )
        answer_text = self.llm.chat(SYSTEM_PROMPT, user_prompt)

        # 只回传来源元信息，不重复回传全文，保持响应轻量
        sources = [
            {"source": h["source"], "chunk_index": h["chunk_index"], "score": round(h["score"], 4)}
            for h in hits
        ]
        return Answer(
            question=question,
            answer=answer_text,
            sources=sources,
            tokens_used=self.llm.cost.summary(),
        )
