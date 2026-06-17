"""Lightweight local vector store: cosine-similarity search with numpy + on-disk
persistence.

Deliberately avoids heavy dependencies like FAISS/Chroma -- for small-to-medium
corpora (up to a few thousand chunks) numpy is fast enough with zero deployment
overhead. For larger datasets this layer can be swapped for pgvector / Qdrant
painlessly, because the interface (add / search / save / load) is cleanly isolated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None  # shape (N, dim)
        self._meta: list[dict] = []              # source text + metadata per vector

    def add(self, vectors: list[list[float]], metadatas: list[dict]) -> None:
        if len(vectors) != len(metadatas):
            raise ValueError("Number of vectors does not match number of metadatas")
        arr = np.array(vectors, dtype=np.float32)
        # Normalize up front so a dot product at search time is cosine similarity
        arr = self._normalize(arr)
        if self._vectors is None:
            self._vectors = arr
        else:
            self._vectors = np.vstack([self._vectors, arr])
        self._meta.extend(metadatas)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12  # avoid division by zero
        return arr / norms

    def search(self, query_vector: list[float], top_k: int) -> list[dict]:
        if self._vectors is None or len(self._meta) == 0:
            raise RuntimeError("Index is empty; run ingest first to build it.")
        q = self._normalize(np.array([query_vector], dtype=np.float32))[0]
        scores = self._vectors @ q  # cosine similarity
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_idx:
            item = dict(self._meta[int(i)])
            item["score"] = float(scores[int(i)])
            results.append(item)
        return results

    @property
    def size(self) -> int:
        return len(self._meta)

    # ---- Persistence ----
    def save(self, index_path: str, meta_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
        if self._vectors is None:
            raise RuntimeError("No vectors to save")
        np.savez_compressed(index_path, vectors=self._vectors)
        Path(meta_path).write_text(
            json.dumps(self._meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "VectorStore":
        store = cls()
        if not Path(index_path).exists() or not Path(meta_path).exists():
            raise FileNotFoundError(
                "Index files not found; run first: python app.py ingest <docs_dir>"
            )
        data = np.load(index_path)
        store._vectors = data["vectors"]
        store._meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        return store
