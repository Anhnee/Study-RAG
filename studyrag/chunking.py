"""Two chunking methods. Each chunk belongs to exactly one source page."""
from __future__ import annotations
from dataclasses import dataclass
from .documents import Page

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source: str
    page: int
    text: str
    strategy: str
    section: str = ''


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    step = size - overlap
    return [text[i:i+size].strip() for i in range(0, len(text), step) if text[i:i+size].strip()]


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    # Prefer newlines, then spaces, while keeping output size bounded.
    result, current = [], ''
    for line in text.splitlines():
        segments = [line]
        if len(line) > size:
            segments = _fixed(line, size, overlap)
        for segment in segments:
            if len(current) + len(segment) + 1 > size and current:
                result.append(current.strip())
                current = current[-overlap:].strip() if overlap else ''
            if len(segment) > size:
                result.extend(_fixed(segment, size, overlap))
            else:
                current = (current + '\n' + segment).strip()
    if current:
        result.append(current)
    return result


def make_chunks(pages: list[Page], strategy: str = 'recursive', size: int = 750, overlap: int = 100) -> list[Chunk]:
    if strategy not in {'fixed', 'recursive'}:
        raise ValueError('Unknown chunking strategy')
    if not 100 <= size <= 4000 or not 0 <= overlap < size:
        raise ValueError('Invalid chunk size / overlap')
    splitter = _fixed if strategy == 'fixed' else _recursive
    chunks = []
    for page in pages:
        segments = splitter(page.text, size, overlap)
        for i, content in enumerate(segments):
            chunks.append(Chunk(f'{page.document_id}:{page.number}:{strategy}:{i}', page.document_id,
                                page.source, page.number, content, strategy, page.section))
    return chunks
