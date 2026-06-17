"""Document ingestion: read files -> chunk -> embed -> store in the vector store.

Supports .txt / .md / .pdf. Chunking uses a sliding character window with overlap:
simple and robust, and avoids cutting mid-sentence and losing context.
"""
from __future__ import annotations

from pathlib import Path

from .config import settings
from .llm import LLMClient
from .vector_store import VectorStore

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def _read_file(path: Path) -> str:
    """Read plain text content based on file suffix."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as err:
            raise RuntimeError(
                "Reading PDFs requires pypdf; run: pip install pypdf"
            ) from err
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    # Text files: read as UTF-8, tolerating invalid characters
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Sliding-window chunking; adjacent chunks share `overlap` characters."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    step = max(size - overlap, 1)  # prevent an infinite loop when overlap >= size
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def collect_documents(source: str) -> list[Path]:
    """Accepts a single file or a directory; a directory is scanned recursively for
    supported files."""
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {source}")
    if p.is_file():
        return [p] if p.suffix.lower() in SUPPORTED_SUFFIXES else []
    return [
        f for f in sorted(p.rglob("*"))
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def build_index(source: str) -> dict:
    """Main flow: collect -> chunk -> embed -> persist. Returns stats."""
    files = collect_documents(source)
    if not files:
        raise RuntimeError(
            f"No processable documents found under {source} (supported: {SUPPORTED_SUFFIXES})"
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
        raise RuntimeError("Document content is empty; cannot build an index.")

    # Embed in batches to avoid oversized single requests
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
