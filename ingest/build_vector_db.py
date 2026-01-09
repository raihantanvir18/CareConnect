"""Build a local FAISS vector store from hospital informational documents.

Scope (Step 4 only):
- Ingest hospital informational content (About, Services, Branch info, FAQs)
- Uses local files: .txt / .md / .pdf (if present)
- Chunk text to ~300–500 tokens with overlap
- Build FAISS index + save locally with metadata

Non-goals:
- Do NOT ingest doctor data
- Do NOT create chat/LLM endpoints

Folder conventions:
- Put files under: data/hospital_docs/
  Examples:
    data/hospital_docs/about.md                -> category "about"
    data/hospital_docs/services/*.md           -> category "services"
    data/hospital_docs/branches/*.pdf          -> category "branches"
    data/hospital_docs/faqs.txt                -> category "faqs"

Output:
- data/vector_store/faiss.index
- data/vector_store/chunks.jsonl
- data/vector_store/manifest.json

Usage (PowerShell):
  cd "d:/Semester/3-2/Hospital chatbot/hospital-chatbot"

  # Mock embeddings (default, no API key needed)
  py -3.13 -m ingest.build_vector_db

    # Optional local embeddings (requires sentence-transformers)
    py -3.13 -m pip install sentence-transformers
    py -3.13 -m ingest.build_vector_db --embeddings local
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field


logger = logging.getLogger("hospital_chatbot.ingest.build_vector_db")


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


class ChunkMetadata(BaseModel):
    source: str
    category: str
    chunk_index: int
    content_sha256: str


class ChunkRecord(BaseModel):
    id: int
    text: str
    metadata: ChunkMetadata


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _infer_category(file_path: Path, docs_root: Path) -> str:
    """Infer category from the first directory under docs_root, else filename."""

    try:
        rel = file_path.relative_to(docs_root)
    except ValueError:
        return "general"

    parts = list(rel.parts)
    if len(parts) >= 2:
        return _slug(parts[0]) or "general"

    # file directly under root
    return _slug(file_path.stem) or "general"


def _slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_doc_files(docs_root: Path) -> List[Path]:
    if not docs_root.exists():
        return []

    files: List[Path] = []
    for path in docs_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        files.append(path)

    return sorted(files)


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def read_pdf_file(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pieces: List[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pieces.append(txt)
    return "\n\n".join(pieces)


def load_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return read_text_file(path)
    if suffix == ".pdf":
        return read_pdf_file(path)
    raise ValueError(f"Unsupported file type: {suffix}")


class Tokenizer:
    """Tokenize text into token ids, preferring tiktoken if available."""

    def __init__(self) -> None:
        self._mode: Literal["tiktoken", "fallback"]
        self._encoding: Any

        try:
            import tiktoken  # type: ignore

            self._encoding = tiktoken.get_encoding("cl100k_base")
            self._mode = "tiktoken"
            logger.info("Tokenizer: tiktoken (cl100k_base)")
        except Exception:
            self._encoding = None
            self._mode = "fallback"
            logger.info("Tokenizer: fallback (word-based approximation)")

    def encode(self, text: str) -> List[int]:
        if self._mode == "tiktoken":
            return list(self._encoding.encode(text))

        # fallback: treat each word as a token id (stable hash)
        words = text.split()
        return [int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16) for w in words]

    def decode(self, tokens: Sequence[int], original_text: str) -> str:
        if self._mode == "tiktoken":
            return self._encoding.decode(list(tokens))

        # fallback decode: we cannot reliably reconstruct; instead re-chunk by words
        words = original_text.split()
        # tokens length == words length in fallback
        return " ".join(words[: len(tokens)])


def chunk_text(
    text: str,
    *,
    chunk_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
) -> List[str]:
    cleaned = _normalize_text(text)
    if not cleaned:
        return []

    tokens = tokenizer.encode(cleaned)
    if not tokens:
        return []

    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be > 0")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be >= 0")
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be < chunk_tokens")

    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_tokens, len(tokens))

        if tokenizer._mode == "tiktoken":
            chunk = tokenizer.decode(tokens[start:end], cleaned)
        else:
            # fallback: re-slice by words
            words = cleaned.split()
            chunk = " ".join(words[start:end])

        chunk = _normalize_text(chunk)
        if chunk:
            chunks.append(chunk)

        if end >= len(tokens):
            break
        start = end - overlap_tokens

    return chunks


class EmbeddingsProvider:
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class MockEmbeddings(EmbeddingsProvider):
    """Deterministic, local embeddings (for dev / no API key).

    Not semantically strong, but stable and works end-to-end.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return "mock"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            h = hashlib.sha256(text.encode("utf-8")).digest()
            # Expand hash into float32 values
            raw = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
            # Repeat to fill dimension
            tiled = np.tile(raw, int(np.ceil(self._dimension / raw.size)))[: self._dimension]
            vec = (tiled - tiled.mean()) / (tiled.std() + 1e-6)
            vecs[i] = vec
        return vecs

class LocalSentenceTransformerEmbeddings(EmbeddingsProvider):
    """Local embeddings via sentence-transformers.

    This keeps the RAG pipeline LLM-agnostic and avoids external API keys.
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install with: py -3.13 -m pip install sentence-transformers"
            ) from exc

        self._model_name = model
        self._model = SentenceTransformer(model)

    @property
    def name(self) -> str:
        return f"local:{self._model_name}"

    @property
    def dimension(self) -> int:
        # SentenceTransformer exposes embedding dimension
        return int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        mat = self._model.encode(list(texts), normalize_embeddings=False, show_progress_bar=False)
        return np.asarray(mat, dtype=np.float32)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def build_faiss_index(embeddings: np.ndarray):
    import faiss  # type: ignore

    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def write_vector_store(
    *,
    out_dir: Path,
    index,
    records: Sequence[ChunkRecord],
    manifest: Dict[str, Any],
) -> None:
    import faiss  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_dir / "faiss.index"
    chunks_path = out_dir / "chunks.jsonl"
    manifest_path = out_dir / "manifest.json"

    faiss.write_index(index, str(index_path))

    with chunks_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build FAISS vector store from hospital docs")
    parser.add_argument(
        "--docs-dir",
        type=str,
        default=str(Path("data") / "hospital_docs"),
        help="Directory containing hospital informational docs (default: data/hospital_docs)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path("data") / "vector_store"),
        help="Output directory for vector store (default: data/vector_store)",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=400,
        help="Chunk size in tokens (default: 400; recommended 300–500)",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=60,
        help="Chunk overlap in tokens (default: 60)",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        choices=["mock", "local"],
        default="mock",
        help="Embeddings provider (default: mock).",
    )
    parser.add_argument(
        "--local-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Local sentence-transformers model (used if --embeddings local)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    docs_dir = Path(args.docs_dir)
    out_dir = Path(args.out_dir)

    files = iter_doc_files(docs_dir)
    if not files:
        logger.error(
            "No documents found in %s. Add .txt/.md/.pdf files under data/hospital_docs/ and re-run.",
            docs_dir.as_posix(),
        )
        return 2

    tokenizer = Tokenizer()

    if args.embeddings == "local":
        try:
            embedder = LocalSentenceTransformerEmbeddings(model=args.local_model)
        except Exception as exc:
            logger.error("Failed to initialize local embeddings: %s", exc)
            return 2
    else:
        embedder = MockEmbeddings()

    records: List[ChunkRecord] = []

    next_id = 0
    for path in files:
        category = _infer_category(path, docs_dir)
        try:
            raw_text = load_document_text(path)
        except Exception as exc:
            logger.warning("Skipping unreadable file %s: %s", path.as_posix(), exc)
            continue

        chunks = chunk_text(
            raw_text,
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            tokenizer=tokenizer,
        )

        if not chunks:
            logger.warning("No text extracted from %s", path.as_posix())
            continue

        for i, chunk in enumerate(chunks):
            records.append(
                ChunkRecord(
                    id=next_id,
                    text=chunk,
                    metadata=ChunkMetadata(
                        source=path.as_posix(),
                        category=category,
                        chunk_index=i,
                        content_sha256=_sha256(chunk),
                    ),
                )
            )
            next_id += 1

        logger.info("Loaded %s chunks from %s (category=%s)", len(chunks), path.name, category)

    if not records:
        logger.error("No chunks created. Check document contents in %s", docs_dir.as_posix())
        return 1

    texts = [r.text for r in records]

    # Embed in manageable batches
    batch_size = 64 if isinstance(embedder, LocalSentenceTransformerEmbeddings) else 256
    vectors: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        mat = embedder.embed_texts(batch)
        vectors.append(mat)

    embeddings = np.vstack(vectors)

    # Normalize so inner product approximates cosine similarity
    embeddings = _l2_normalize(embeddings)

    index = build_faiss_index(embeddings)

    manifest: Dict[str, Any] = {
        "created_at_utc": _now_utc_iso(),
        "docs_dir": docs_dir.as_posix(),
        "out_dir": out_dir.as_posix(),
        "chunk_tokens": args.chunk_tokens,
        "overlap_tokens": args.overlap_tokens,
        "embeddings": embedder.name,
        "embedding_dim": int(embeddings.shape[1]),
        "index": {"type": "IndexFlatIP", "metric": "cosine_via_normalized_ip"},
        "chunks": {"count": len(records)},
        "files": {"count": len(files)},
    }

    write_vector_store(out_dir=out_dir, index=index, records=records, manifest=manifest)

    logger.info(
        "Vector store built: %s chunks from %s files -> %s",
        len(records),
        len(files),
        out_dir.as_posix(),
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
