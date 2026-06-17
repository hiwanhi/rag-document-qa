"""Q&A: embed the question -> retrieve relevant chunks -> build prompt -> have the
model answer "using only the provided context".

Key anti-hallucination design:
1. The system prompt forces the model to use only the provided context, and to say
   so when it doesn't know.
2. Source citations are returned so the client can verify where answers came from.
3. Context is truncated to max_context_chars to control cost.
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
    """Loads the index once and can answer repeatedly (good for CLI sessions and
    API reuse)."""

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.store = VectorStore.load(settings.index_path, settings.meta_path)

    def _build_context(self, hits: list[dict]) -> str:
        """Assemble retrieved chunks into source-tagged context, capping total length."""
        parts: list[str] = []
        used = 0
        for h in hits:
            block = f"[Source: {h['source']}]\n{h['text']}\n"
            if used + len(block) > settings.max_context_chars:
                break  # hit the cost gate, stop appending
            parts.append(block)
            used += len(block)
        return "\n---\n".join(parts)

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        query_vec = self.llm.embed([question])[0]
        hits = self.store.search(query_vec, settings.top_k)
        context = self._build_context(hits)

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the context above."
        )
        answer_text = self.llm.chat(SYSTEM_PROMPT, user_prompt)

        # Return only source metadata, not the full text, to keep responses light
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
