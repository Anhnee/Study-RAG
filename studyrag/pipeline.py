"""Offline ingestion and online evidence-grounded question answering."""
from __future__ import annotations
from pathlib import Path
from .chunking import make_chunks
from .documents import Page
from .search import HybridSearch
from .storage import ingest
from .generation import ABSTAIN, GeminiGenerator, build_context, serialize_context


class StudyRAG:
    def __init__(self, pages: list[Page], strategy='recursive', size=750, overlap=100,
                 searcher: HybridSearch | None = None):
        self.pages = pages
        self.chunks = make_chunks(pages, strategy, size, overlap)
        self.searcher = searcher or HybridSearch(self.chunks)
        self.strategy = strategy

    @classmethod
    def from_files(cls, files: list[tuple[str, bytes]], strategy='recursive', size=750,
                   overlap=100, index_root: Path = Path('data/indexes')) -> 'StudyRAG':
        pages, chunks, searcher, directory = ingest(files, strategy, size, overlap, index_root)
        rag = cls.__new__(cls)
        rag.pages, rag.chunks, rag.searcher, rag.strategy = pages, chunks, searcher, strategy
        rag.index_directory = directory
        return rag

    def ask(self, question: str, top_k=6, rerank=False, *,
            generator=None, max_context_chars=16000) -> dict:
        if not 1 <= top_k <= 100:
            raise ValueError('Top-K phải trong khoảng 1–100.')
        if not question.strip():
            return {'question': question, 'answer': ABSTAIN, 'sources': [],
                    'retrieved_chunks': [], 'verified_evidence': [], 'context': '[]',
                    'answer_mode': 'gemini', 'status': 'insufficient_evidence'}
        hits = self.searcher.search(question, top_k=top_k,
                                    candidate_k=min(16, len(self.chunks)), rerank=rerank)
        retrieved = [{'text': h.chunk.text, 'source': h.chunk.source,
                      'page': h.chunk.page, 'chunk_id': h.chunk.chunk_id,
                      'score': h.score} for h in hits]
        context = build_context(hits, max_chars=max_context_chars)
        llm = generator if generator is not None else GeminiGenerator()
        generated = (llm.generate(question, context) if context
                     else {'answer': ABSTAIN, 'sources': [], 'status': 'insufficient_evidence'})
        return {**generated, 'question': question, 'answer_mode': 'gemini',
                'context': serialize_context(context), 'verified_evidence': [],
                'retrieved_chunks': retrieved}
