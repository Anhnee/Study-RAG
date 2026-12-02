"""Hybrid BM25/FAISS retrieval with RRF and optional local reranker."""
from __future__ import annotations
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from .chunking import Chunk

EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
RERANK_MODEL = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


def tokens(text: str) -> list[str]:
    return re.findall(r'\w+', text.casefold(), flags=re.UNICODE)


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class HybridSearch:
    def __init__(self, chunks: list[Chunk], index_path: Path | None = None):
        if not chunks:
            raise ValueError('Không có chunk hợp lệ.')
        import faiss
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokens(c.text) or ['_'] for c in chunks])
        if index_path is not None and Path(index_path).is_file():
            self.index = faiss.read_index(str(index_path))
            if self.index.ntotal != len(chunks):
                raise ValueError('FAISS index và danh sách chunk không đồng bộ.')
        else:
            vectors = get_embedder().encode(
                [c.text for c in chunks], normalize_embeddings=True, convert_to_numpy=True
            )
            vectors = np.asarray(vectors, dtype='float32')
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def save_index(self, path: Path) -> None:
        import faiss
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    def search(self, question: str, top_k: int = 5, candidate_k: int = 16,
               rerank: bool = False) -> list[Hit]:
        n = min(max(top_k, candidate_k), len(self.chunks))
        bm_scores = np.asarray(self.bm25.get_scores(tokens(question)))
        bm = np.argsort(-bm_scores)[:n].tolist()
        qv = np.asarray(get_embedder().encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        ), dtype='float32')
        _, ids = self.index.search(qv, n)
        vector = [int(i) for i in ids[0] if i >= 0]
        rrf: dict[int, float] = {}
        for ranks in (bm, vector):
            for rank, idx in enumerate(ranks, 1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        candidates = sorted(rrf, key=rrf.get, reverse=True)[:n]
        if rerank:
            scores = get_reranker().predict(
                [(question, self.chunks[i].text) for i in candidates], batch_size=4
            )
            ordered = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
            return [Hit(self.chunks[i], float(score)) for i, score in ordered[:top_k]]
        return [Hit(self.chunks[i], rrf[i]) for i in candidates[:top_k]]
