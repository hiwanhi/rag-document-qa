"""OpenAI wrapper: unified client creation / retries / cost tracking / embedding cache.

Design goals (also the selling points for clients):
1. Cost control: persist embedding results to a cache so repeat content is never
   paid for twice; enforce a token-budget gate.
2. Resilience: automatic retries on transient network errors, with clear messages.
3. Swappable: supports any OpenAI-compatible gateway via base_url.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from openai import OpenAI, APIError, RateLimitError, APITimeoutError

from .config import settings


class CostTracker:
    """Simple token counter + budget gate. In production this can report to a
    monitoring system instead."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embedding_tokens = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.embedding_tokens

    def ensure_within_budget(self) -> None:
        # Raise once over budget to avoid runaway, surprise bills
        if self.total >= self.budget:
            raise RuntimeError(
                f"Token budget limit reached ({self.budget}); stopping calls to "
                f"prevent overspend. Raise TOKEN_BUDGET in .env to continue."
            )

    def summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embedding_tokens": self.embedding_tokens,
            "total_tokens": self.total,
        }


class EmbeddingCache:
    """Persists text-hash -> vector to a local JSON file; repeat content is a
    zero-cost cache hit."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._cache: dict[str, list[float]] = {}
        if self.path.exists():
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                # A corrupt cache should not crash the program; drop and rebuild
                self._cache = {}

    @staticmethod
    def _key(text: str, model: str) -> str:
        return hashlib.sha256(f"{model}::{text}".encode("utf-8")).hexdigest()

    def get(self, text: str, model: str) -> list[float] | None:
        return self._cache.get(self._key(text, model))

    def set(self, text: str, model: str, vector: list[float]) -> None:
        self._cache[self._key(text, model)] = vector

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._cache), encoding="utf-8")


class LLMClient:
    def __init__(self) -> None:
        settings.validate()
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.cost = CostTracker(settings.token_budget)
        self.embed_cache = EmbeddingCache(settings.embed_cache_path)

    # ---- Generic retry wrapper: handles recoverable rate-limit / timeout errors ----
    def _with_retry(self, fn, *, max_attempts: int = 4):
        delay = 1.0
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                return fn()
            except (RateLimitError, APITimeoutError) as err:
                last_err = err
                time.sleep(delay)
                delay *= 2  # exponential backoff
            except APIError as err:
                # Other API errors are generally not retryable; surface clearly
                raise RuntimeError(f"OpenAI API call failed: {err}") from err
        raise RuntimeError(f"Still failing after {max_attempts} retries: {last_err}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed, going through the cache; only request texts that miss."""
        self.cost.ensure_within_budget()
        results: list[list[float] | None] = [None] * len(texts)
        to_request: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            cached = self.embed_cache.get(text, settings.embedding_model)
            if cached is not None:
                results[i] = cached
            else:
                to_request.append((i, text))

        if to_request:
            payload = [t for _, t in to_request]
            resp = self._with_retry(
                lambda: self.client.embeddings.create(
                    model=settings.embedding_model, input=payload
                )
            )
            self.cost.embedding_tokens += resp.usage.total_tokens
            for (idx, text), item in zip(to_request, resp.data):
                vec = item.embedding
                results[idx] = vec
                self.embed_cache.set(text, settings.embedding_model, vec)
            self.embed_cache.flush()

        return [r for r in results if r is not None]

    def chat(self, system: str, user: str) -> str:
        """Single-turn answer generation."""
        self.cost.ensure_within_budget()
        resp = self._with_retry(
            lambda: self.client.chat.completions.create(
                model=settings.chat_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,  # Q&A should be stable, low creativity
            )
        )
        usage = resp.usage
        self.cost.prompt_tokens += usage.prompt_tokens
        self.cost.completion_tokens += usage.completion_tokens
        return resp.choices[0].message.content or ""
