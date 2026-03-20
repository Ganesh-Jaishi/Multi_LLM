"""
utils/rag_utils.py — Retrieval-Augmented Generation utilities.

Handles:
  - Text extraction from PDF / TXT / DOCX files
  - Chunking with overlap
  - Building a FAISS vector index
  - Semantic similarity search
"""

import io
import logging
import numpy as np
from typing import List, Tuple

from config.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS
from models.embeddings import embed_texts, embed_query

logger = logging.getLogger(__name__)


# ── Text Extraction ───────────────────────────────────────────────────────────

def extract_text_from_file(uploaded_file) -> str:
    """
    Extract plain text from an uploaded Streamlit file object.
    Supports: .txt, .pdf, .docx
    """
    filename = uploaded_file.name.lower()
    raw      = uploaded_file.read()

    try:
        if filename.endswith(".txt"):
            return raw.decode("utf-8", errors="ignore")

        elif filename.endswith(".pdf"):
            try:
                import pypdf
                reader = pypdf.PdfReader(io.BytesIO(raw))
                return "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
            except ImportError:
                raise ImportError("pypdf not installed. Run: pip install pypdf")

        elif filename.endswith(".docx"):
            try:
                import docx
                doc = docx.Document(io.BytesIO(raw))
                return "\n".join(para.para for para in doc.paragraphs)
            except ImportError:
                raise ImportError("python-docx not installed. Run: pip install python-docx")

        else:
            logger.warning("Unsupported file type: %s", filename)
            return ""

    except Exception as e:
        logger.error("Text extraction error for %s: %s", filename, e)
        return ""


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int  = CHUNK_SIZE,
    overlap: int     = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping character-level chunks.
    """
    if not text.strip():
        return []
    chunks = []
    start  = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


# ── FAISS Vector Store ────────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Lightweight in-memory FAISS vector store for semantic search.
    """

    def __init__(self):
        self.index   = None
        self.chunks  : List[str] = []
        self.sources : List[str] = []

    def build(self, chunks: List[str], source_name: str = "document") -> None:
        """Embed chunks and build a flat L2 FAISS index."""
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

        if not chunks:
            logger.warning("No chunks provided to build index.")
            return

        logger.info("Building FAISS index with %d chunks…", len(chunks))
        embeddings = embed_texts(chunks).astype("float32")

        dim        = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        self.chunks  = chunks
        self.sources = [source_name] * len(chunks)
        logger.info("FAISS index ready (%d vectors, dim=%d).", len(chunks), dim)

    def add(self, chunks: List[str], source_name: str = "document") -> None:
        """Add more chunks to an existing index (or build one if empty)."""
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

        if not chunks:
            return
        embeddings = embed_texts(chunks).astype("float32")

        if self.index is None:
            dim        = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.chunks  += chunks
        self.sources += [source_name] * len(chunks)

    def search(
        self,
        query:   str,
        top_k:   int = TOP_K_RESULTS,
    ) -> List[Tuple[str, str, float]]:
        """
        Return top-k (chunk, source, distance) tuples for a query.
        """
        if self.index is None or len(self.chunks) == 0:
            return []

        q_emb  = embed_query(query).astype("float32").reshape(1, -1)
        k      = min(top_k, len(self.chunks))
        dists, idxs = self.index.search(q_emb, k)

        results = []
        for dist, idx in zip(dists[0], idxs[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], self.sources[idx], float(dist)))
        return results

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0


# ── Context Builder ───────────────────────────────────────────────────────────

def build_rag_context(results: List[Tuple[str, str, float]]) -> str:
    """
    Format retrieved chunks into a context block for the LLM prompt.
    """
    if not results:
        return ""
    lines = ["## Relevant Document Excerpts\n"]
    for i, (chunk, source, dist) in enumerate(results, 1):
        lines.append(f"[{i}] (Source: {source})\n{chunk}\n")
    return "\n".join(lines)
