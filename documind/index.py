"""Vector index (ChromaDB) + keyword index (BM25), hybrid search and re-ranking.

Search pipeline for a question:
  1. vector search   - cosine similarity between the question embedding and chunk embeddings (Chroma)
  2. keyword search  - BM25 over the same chunks (good for exact terms like "RIDDOR" or "0845")
  3. fusion          - Reciprocal Rank Fusion (RRF) of both ranked lists
  4. re-ranking      - a cross-encoder reads (question, chunk) pairs and re-scores the top candidates
Metadata filtering: every search can be limited to some documents (Chroma `where` filter).
"""
import re
import threading
import uuid
from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_pages
from .config import MODEL_CACHE, settings
from .loader import Page

_models_lock = threading.Lock()
_embedder = None
_reranker = None


def get_embedder():
    global _embedder
    with _models_lock:
        if _embedder is None:
            from fastembed import TextEmbedding
            _embedder = TextEmbedding(settings.embedding_model, cache_dir=str(MODEL_CACHE))
    return _embedder


def get_reranker():
    global _reranker
    with _models_lock:
        if _reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _reranker = TextCrossEncoder(settings.reranker_model, cache_dir=str(MODEL_CACHE))
    return _reranker


def embed_passages(texts: list[str]) -> np.ndarray:
    return np.array(list(get_embedder().passage_embed(texts, batch_size=32)), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    # bge models expect a short instruction in front of queries (fastembed adds it)
    return np.array(next(iter(get_embedder().query_embed(text))), dtype=np.float32)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower())


@dataclass
class Hit:
    chunk: Chunk
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fused: float = 0.0
    rerank: float | None = None

    @property
    def score(self) -> float:
        return self.rerank if self.rerank is not None else self.fused


_client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True))


class DocumentIndex:
    """All chunks of one document library (e.g. the sample docs, or one user's uploads)."""

    def __init__(self, strategy: str = "recursive", name: str | None = None):
        self.strategy = strategy
        self.collection = _client.create_collection(
            name=name or f"lib-{uuid.uuid4().hex[:12]}", metadata={"hnsw:space": "cosine"})
        self.chunks: list[Chunk] = []
        self.pages: dict[tuple[str, int], str] = {}
        self.documents: dict[str, dict] = {}
        self.pdf_bytes: dict[str, bytes] = {}
        self._bm25 = None
        self._lock = threading.Lock()

    # ---------- indexing ----------
    def add_document(self, pages: list[Page], pdf_bytes: bytes | None = None) -> int:
        if not pages:
            return 0
        doc_id = pages[0].doc_id
        if doc_id in self.documents:
            return 0
        chunks = chunk_pages(pages, self.strategy)
        if chunks:
            vectors = embed_passages([c.text for c in chunks])
            self.collection.add(
                ids=[c.chunk_id for c in chunks],
                embeddings=vectors.tolist(),
                documents=[c.text for c in chunks],
                metadatas=[{"doc_id": c.doc_id, "title": c.title, "page": c.page} for c in chunks],
            )
        with self._lock:
            self.chunks.extend(chunks)
            for p in pages:
                self.pages[(p.doc_id, p.page)] = p.text
            self.documents[doc_id] = {"doc_id": doc_id, "title": pages[0].title,
                                      "pages": max(p.page for p in pages), "chunks": len(chunks)}
            if pdf_bytes is not None:
                self.pdf_bytes[doc_id] = pdf_bytes
            self._bm25 = None
        return len(chunks)

    def remove_document(self, doc_id: str):
        with self._lock:
            self.collection.delete(where={"doc_id": doc_id})
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self.pages = {k: v for k, v in self.pages.items() if k[0] != doc_id}
            self.documents.pop(doc_id, None)
            self.pdf_bytes.pop(doc_id, None)
            self._bm25 = None

    def close(self):
        """Delete this library's Chroma collection (frees memory)."""
        try:
            _client.delete_collection(self.collection.name)
        except Exception:
            pass

    def _bm25_index(self):
        with self._lock:
            if self._bm25 is None and self.chunks:
                self._bm25 = (BM25Okapi([tokenize(c.text) for c in self.chunks]), list(self.chunks))
            return self._bm25

    # ---------- search ----------
    def search(self, query: str, k: int | None = None, mode: str = "hybrid", rerank: bool = True,
               doc_ids: list[str] | None = None, candidates: int | None = None) -> list[Hit]:
        """mode: 'vector', 'bm25' or 'hybrid'. doc_ids limits the search to those documents."""
        k = k or settings.top_k
        n = candidates or settings.candidates
        if not self.chunks:
            return []
        by_id = {c.chunk_id: c for c in self.chunks}
        hits: dict[str, Hit] = {}

        if mode in ("vector", "hybrid"):
            where = None
            if doc_ids:
                where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
            res = self.collection.query(query_embeddings=[embed_query(query).tolist()],
                                        n_results=min(n, len(self.chunks)), where=where)
            for rank, cid in enumerate(res["ids"][0], 1):
                if cid in by_id:
                    hits.setdefault(cid, Hit(by_id[cid])).vector_rank = rank

        if mode in ("bm25", "hybrid"):
            bm25, bm_chunks = self._bm25_index()
            scores = bm25.get_scores(tokenize(query))
            order = np.argsort(-scores)
            rank = 0
            for i in order:
                c = bm_chunks[i]
                if scores[i] <= 0 or rank >= n:
                    break
                if doc_ids and c.doc_id not in doc_ids:
                    continue
                rank += 1
                hits.setdefault(c.chunk_id, Hit(c)).bm25_rank = rank

        # Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) over the lists the chunk appears in
        for h in hits.values():
            h.fused = sum(1.0 / (60 + r) for r in (h.vector_rank, h.bm25_rank) if r is not None)
        ranked = sorted(hits.values(), key=lambda h: -h.fused)[:n]

        if rerank and ranked:
            scores = list(get_reranker().rerank(query, [h.chunk.text for h in ranked], batch_size=32))
            for h, s in zip(ranked, scores):
                h.rerank = float(s)
            ranked.sort(key=lambda h: -h.rerank)
        return ranked[:k]
