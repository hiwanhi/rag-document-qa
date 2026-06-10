"""集中管理配置：所有可调参数都从环境变量读取，带安全默认值。

这样客户部署时只需改 .env，不用动代码——这是「生产级」而非 demo 的基本要求。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# 加载项目根目录下的 .env 文件（如果存在）
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # ---- OpenAI 接入 ----
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    # 允许指向兼容 OpenAI 协议的网关（如自建代理、Azure、国产兼容服务）
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None

    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # ---- 切分参数 ----
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))        # 每块约多少字符
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))  # 相邻块重叠，避免切断语义

    # ---- 检索参数 ----
    top_k: int = int(os.getenv("TOP_K", "4"))  # 召回多少块喂给模型

    # ---- 成本 / 安全控制 ----
    # 单次请求最多注入多少字符的上下文，防止把超长文档塞进 prompt 导致费用爆炸
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))
    # 每次会话累计的 token 预算上限，超过即拒绝继续调用（硬性成本闸门）
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "200000"))

    # ---- 本地存储路径 ----
    index_path: str = os.getenv("INDEX_PATH", "storage/index.npz")
    meta_path: str = os.getenv("META_PATH", "storage/meta.json")
    embed_cache_path: str = os.getenv("EMBED_CACHE_PATH", "storage/embed_cache.json")

    def validate(self) -> None:
        """启动时做基本校验，把错误前置而不是等到调用 API 才崩。"""
        if not self.openai_api_key:
            raise RuntimeError(
                "缺少 OPENAI_API_KEY，请复制 .env.example 为 .env 并填入你的 key。"
            )


settings = Settings()
