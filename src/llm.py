"""OpenAI 封装层：统一处理 客户端创建 / 重试 / 成本统计 / 嵌入缓存。

设计目标（也是给客户看的卖点）：
1. 成本控制：嵌入结果落盘缓存，重复内容不再重复付费；维护 token 预算闸门。
2. 健壮性：网络抖动自动重试，错误信息清晰可读。
3. 可替换：通过 base_url 支持任意 OpenAI 兼容网关。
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
    """简单的 token 计数 + 预算闸门。生产中可换成上报到监控系统。"""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embedding_tokens = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.embedding_tokens

    def ensure_within_budget(self) -> None:
        # 超预算直接抛错，避免「跑飞」产生意外账单
        if self.total >= self.budget:
            raise RuntimeError(
                f"已达到 token 预算上限 ({self.budget})，为防止超支已停止调用。"
                f"可在 .env 调高 TOKEN_BUDGET。"
            )

    def summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embedding_tokens": self.embedding_tokens,
            "total_tokens": self.total,
        }


class EmbeddingCache:
    """把 文本哈希 -> 向量 持久化到本地 JSON，重复内容零成本命中。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._cache: dict[str, list[float]] = {}
        if self.path.exists():
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                # 缓存损坏不应让整个程序崩溃，丢弃重建即可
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

    # ---- 通用重试包装：处理限流 / 超时这类可恢复错误 ----
    def _with_retry(self, fn, *, max_attempts: int = 4):
        delay = 1.0
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                return fn()
            except (RateLimitError, APITimeoutError) as err:
                last_err = err
                time.sleep(delay)
                delay *= 2  # 指数退避
            except APIError as err:
                # 其它 API 错误一般不可重试，直接抛出清晰信息
                raise RuntimeError(f"OpenAI API 调用失败：{err}") from err
        raise RuntimeError(f"重试 {max_attempts} 次后仍失败：{last_err}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入，自动走缓存，只对未命中的文本发起请求。"""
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
        """单轮对话生成答案。"""
        self.cost.ensure_within_budget()
        resp = self._with_retry(
            lambda: self.client.chat.completions.create(
                model=settings.chat_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,  # 问答场景要稳定、少发挥
            )
        )
        usage = resp.usage
        self.cost.prompt_tokens += usage.prompt_tokens
        self.cost.completion_tokens += usage.completion_tokens
        return resp.choices[0].message.content or ""
