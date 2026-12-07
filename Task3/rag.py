"""The RAG system under test: loading, chunking, retrieval (semantic / BM25 / hybrid / rerank), generation."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def norm(text: str) -> str:
    """Lower-case + collapse whitespace. Used to match evidence spans inside chunks."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Chunk:
    id: str
    doc: str
    text: str


def load_docs(docs_dir: Path) -> dict[str, str]:
    return {p.name: re.sub(r"\s+", " ", p.read_text(encoding="utf-8")).strip()
            for p in sorted(docs_dir.glob("*.txt"))}


def chunk_docs(docs: dict[str, str], size: int, overlap: int) -> list[Chunk]:
    """Sliding word window, chunked per document. size/overlap are in words."""
    assert overlap < size
    stride = size - overlap
    chunks = []
    for name, text in docs.items():
        words = text.split()
        for i, start in enumerate(range(0, len(words), stride)):
            chunks.append(Chunk(f"{name}#{i}", name, " ".join(words[start:start + size])))
            if start + size >= len(words):
                break
    return chunks


_embedder = None
_reranker = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rrf(rank_lists: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: merge several ranked lists of chunk indices into one."""
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for pos, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    """mode: 'semantic' | 'hybrid'.  rerank: apply a cross-encoder on the candidate pool."""

    def __init__(self, chunks: list[Chunk], mode: str = "semantic", rerank: bool = False, pool: int = 10):
        self.chunks, self.mode, self.rerank, self.pool = chunks, mode, rerank, pool
        texts = [c.text for c in chunks]
        self.emb = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts]) if mode == "hybrid" else None
        self.reranker = get_reranker() if rerank else None

    def search(self, query: str, k: int = 10) -> list[Chunk]:
        n = len(self.chunks)
        q = get_embedder().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sem_rank = list(np.argsort(-(self.emb @ q)))
        if self.mode == "hybrid":
            bm_scores = self.bm25.get_scores(tokenize(query))
            bm_rank = list(np.argsort(-bm_scores))
            ranked = rrf([sem_rank[: self.pool * 2], bm_rank[: self.pool * 2]])
        else:
            ranked = sem_rank
        cand = ranked[: max(self.pool, k)] if self.rerank else ranked[:k]
        if self.rerank:
            scores = self.reranker.predict([(query, self.chunks[i].text) for i in cand], show_progress_bar=False)
            cand = [cand[j] for j in np.argsort(-np.asarray(scores))]
        return [self.chunks[int(i)] for i in cand[:k]]


GEN_SYSTEM = ("You are a company-policy assistant. Answer the question using ONLY the provided context. "
              "Be concise (1-2 sentences). If the context does not contain the answer, reply exactly: "
              "\"I don't know based on the provided documents.\"")


def generate_answer(llm, question: str, chunks: list[Chunk]) -> dict:
    context = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
    return llm.chat(GEN_SYSTEM, f"Context:\n{context}\n\nQuestion: {question}\nAnswer:", max_tokens=200)
