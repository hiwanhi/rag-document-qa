"""文档摄入：读取文件 -> 切分成块 -> 嵌入 -> 存入向量库。

支持 .txt / .md / .pdf。切分采用「按字符滑动窗口 + 重叠」，
简单稳健，避免在句子中间硬切丢失上下文。
"""
from __future__ import annotations

from pathlib import Path

from .config import settings
from .llm import LLMClient
from .vector_store import VectorStore

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def _read_file(path: Path) -> str:
    """根据后缀读取纯文本内容。"""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as err:
            raise RuntimeError(
                "读取 PDF 需要 pypdf，请先 pip install pypdf"
            ) from err
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    # 文本类直接按 UTF-8 读，容错非法字符
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """滑动窗口切分，相邻块保留 overlap 个字符的重叠。"""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    step = max(size - overlap, 1)  # 防止 overlap >= size 造成死循环
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def collect_documents(source: str) -> list[Path]:
    """支持传入单个文件或目录；目录则递归收集受支持的文件。"""
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"路径不存在：{source}")
    if p.is_file():
        return [p] if p.suffix.lower() in SUPPORTED_SUFFIXES else []
    return [
        f for f in sorted(p.rglob("*"))
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def build_index(source: str) -> dict:
    """主流程：收集 -> 切分 -> 嵌入 -> 落盘。返回统计信息。"""
    files = collect_documents(source)
    if not files:
        raise RuntimeError(
            f"在 {source} 下没有找到可处理的文档（支持 {SUPPORTED_SUFFIXES}）"
        )

    llm = LLMClient()
    store = VectorStore()

    all_chunks: list[str] = []
    all_meta: list[dict] = []
    for f in files:
        text = _read_file(f)
        chunks = _chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        for idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_meta.append({"source": str(f), "chunk_index": idx, "text": chunk})

    if not all_chunks:
        raise RuntimeError("文档内容为空，无法建立索引。")

    # 分批嵌入，避免单次请求过大
    batch = 64
    vectors: list[list[float]] = []
    for i in range(0, len(all_chunks), batch):
        vectors.extend(llm.embed(all_chunks[i : i + batch]))

    store.add(vectors, all_meta)
    store.save(settings.index_path, settings.meta_path)

    return {
        "files": len(files),
        "chunks": len(all_chunks),
        "tokens_used": llm.cost.summary(),
        "index_path": settings.index_path,
    }
