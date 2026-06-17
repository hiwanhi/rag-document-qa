"""Central configuration: every tunable parameter is read from environment
variables with safe defaults.

This way deploying only requires editing .env, never the code -- a baseline
requirement for "production-grade" rather than a demo.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load the .env file from the project root (if present)
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # ---- OpenAI access ----
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    # Allow pointing at an OpenAI-compatible gateway (self-hosted proxy, Azure, etc.)
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None

    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # ---- Chunking ----
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))        # approx chars per chunk
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))  # overlap to avoid cutting semantics

    # ---- Retrieval ----
    top_k: int = int(os.getenv("TOP_K", "4"))  # how many chunks to feed the model

    # ---- Cost / safety controls ----
    # Max characters of context injected per request, to stop oversized documents
    # from blowing up prompt cost.
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))
    # Hard token budget accumulated per session; once exceeded, further calls are
    # refused (hard cost gate).
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "200000"))

    # ---- Local storage paths ----
    index_path: str = os.getenv("INDEX_PATH", "storage/index.npz")
    meta_path: str = os.getenv("META_PATH", "storage/meta.json")
    embed_cache_path: str = os.getenv("EMBED_CACHE_PATH", "storage/embed_cache.json")

    def validate(self) -> None:
        """Validate basic settings at startup, surfacing errors early instead of
        crashing only once the API is called."""
        if not self.openai_api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY. Copy .env.example to .env and add your key."
            )


settings = Settings()
