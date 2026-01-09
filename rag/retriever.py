from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel


logger = logging.getLogger("hospital_chatbot.rag.retriever")


class ChunkMetadata(BaseModel):
    source: str
    category: str
    chunk_index: int
    content_sha256: str


class ChunkRecord(BaseModel):
    id: int
    text: str
    metadata: ChunkMetadata


class RetrievalResult(BaseModel):
    score: float
    text: str
    metadata: ChunkMetadata


class EmbeddingsProvider:
    """LLM-agnostic embeddings interface.

    The retriever only needs vectors; it does not know anything about any LLM.
    """

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class MockEmbeddings(EmbeddingsProvider):
    """Deterministic embeddings compatible with ingest.build_vector_db.MockEmbeddings."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    @property
    def name(self) -> str:
        return "mock"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        import hashlib

        vecs = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            h = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
            tiled = np.tile(raw, int(np.ceil(self._dimension / raw.size)))[: self._dimension]
            vec = (tiled - tiled.mean()) / (tiled.std() + 1e-6)
            vecs[i] = vec
        return vecs


class SentenceTransformerEmbeddings(EmbeddingsProvider):
    """Local embeddings using sentence-transformers (for queries)."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model_name = model
        self._model = SentenceTransformer(model)

    @property
    def name(self) -> str:
        return f"local:{self._model_name}"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        mat = self._model.encode(list(texts), normalize_embeddings=False, show_progress_bar=False)
        return np.asarray(mat, dtype=np.float32)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


@dataclass
class VectorStore:
    index: Any
    chunks: List[ChunkRecord]
    manifest: Dict[str, Any]


def load_vector_store(store_dir: Path) -> VectorStore:
    """Load FAISS index + chunks + manifest from disk."""

    import faiss  # type: ignore

    index_path = store_dir / "faiss.index"
    chunks_path = store_dir / "chunks.jsonl"
    manifest_path = store_dir / "manifest.json"

    if not index_path.exists() or not chunks_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"Vector store missing required files in {store_dir.as_posix()}. "
            "Expected: faiss.index, chunks.jsonl, manifest.json"
        )

    index = faiss.read_index(str(index_path))

    chunks: List[ChunkRecord] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(ChunkRecord.model_validate_json(line))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be a JSON object")

    return VectorStore(index=index, chunks=chunks, manifest=manifest)


def ensure_compatible_embeddings(store: VectorStore, embedder: EmbeddingsProvider) -> None:
    """Validate that the embedding model used for retrieval matches the index."""

    expected_name = str(store.manifest.get("embeddings", ""))
    embedding_dim = store.manifest.get("embedding_dim")

    # Name is informational (but useful to prevent accidental mismatches).
    if expected_name and expected_name != embedder.name:
        raise ValueError(
            "Embedding mismatch: vector store was built with "
            f"'{expected_name}', but retriever is using '{embedder.name}'. "
            "Rebuild the vector store with the same embeddings provider."
        )

    # Dimension mismatch is a hard error.
    if isinstance(embedding_dim, int):
        index_dim = int(store.index.d)
        if embedding_dim != index_dim:
            raise ValueError(
                f"Vector store dimension mismatch: manifest_dim={embedding_dim} index_dim={index_dim}."
            )


def retrieve(
    store: VectorStore,
    *,
    query: str,
    embedder: EmbeddingsProvider,
    top_k: int = 5,
    category: Optional[str] = None,
) -> List[RetrievalResult]:
    """Return top-k chunks by cosine similarity.

    This returns raw context chunks + metadata only (LLM-agnostic).
    """

    query_clean = (query or "").strip()
    if not query_clean:
        return []

    if top_k <= 0:
        return []

    ensure_compatible_embeddings(store, embedder)

    q = embedder.embed_texts([query_clean]).astype(np.float32)
    q = _l2_normalize(q)

    scores, ids = store.index.search(q, top_k)
    out: List[RetrievalResult] = []

    for score, chunk_id in zip(scores[0].tolist(), ids[0].tolist()):
        if chunk_id < 0:
            continue
        if chunk_id >= len(store.chunks):
            continue

        chunk = store.chunks[int(chunk_id)]
        if category and chunk.metadata.category != category:
            continue

        out.append(
            RetrievalResult(
                score=float(score),
                text=chunk.text,
                metadata=chunk.metadata,
            )
        )

    return out
