"""轻量本地向量库：用 numpy 做余弦相似度检索 + 落盘持久化。

刻意不引入 FAISS/Chroma 等重依赖——对中小文档量（几千块以内）numpy 足够快，
部署零负担。如果客户数据量大，这一层可以无痛替换成 pgvector / Qdrant，
因为接口（add / search / save / load）已经隔离干净。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None  # 形状 (N, dim)
        self._meta: list[dict] = []              # 每个向量对应的原文与来源

    def add(self, vectors: list[list[float]], metadatas: list[dict]) -> None:
        if len(vectors) != len(metadatas):
            raise ValueError("向量数量与元数据数量不一致")
        arr = np.array(vectors, dtype=np.float32)
        # 预先归一化，检索时直接点积即为余弦相似度
        arr = self._normalize(arr)
        if self._vectors is None:
            self._vectors = arr
        else:
            self._vectors = np.vstack([self._vectors, arr])
        self._meta.extend(metadatas)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12  # 防止除零
        return arr / norms

    def search(self, query_vector: list[float], top_k: int) -> list[dict]:
        if self._vectors is None or len(self._meta) == 0:
            raise RuntimeError("索引为空，请先运行 ingest 建立索引。")
        q = self._normalize(np.array([query_vector], dtype=np.float32))[0]
        scores = self._vectors @ q  # 余弦相似度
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

    # ---- 持久化 ----
    def save(self, index_path: str, meta_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
        if self._vectors is None:
            raise RuntimeError("没有可保存的向量")
        np.savez_compressed(index_path, vectors=self._vectors)
        Path(meta_path).write_text(
            json.dumps(self._meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "VectorStore":
        store = cls()
        if not Path(index_path).exists() or not Path(meta_path).exists():
            raise FileNotFoundError(
                "找不到索引文件，请先运行：python app.py ingest <文档目录>"
            )
        data = np.load(index_path)
        store._vectors = data["vectors"]
        store._meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        return store
