"""Versioned local snapshot: metadata/chunks plus a FAISS index."""
from __future__ import annotations
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from .chunking import Chunk, make_chunks
from .documents import Page, read_pdf
from .search import HybridSearch, EMBEDDING_MODEL


def corpus_key(files: list[tuple[str, bytes]], strategy: str, size: int, overlap: int) -> str:
    digest = hashlib.sha256()
    for name, data in sorted(files, key=lambda pair: (pair[0], hashlib.sha256(pair[1]).hexdigest())):
        digest.update(name.encode('utf-8'))
        digest.update(hashlib.sha256(data).digest())
    digest.update(f'{strategy}:{size}:{overlap}:{EMBEDDING_MODEL}:v3'.encode())
    return digest.hexdigest()[:20]


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chunk_digest(rows: list[dict]) -> str:
    """Protect FAISS row positions from a mismatched chunk snapshot."""
    material = json.dumps([(row['chunk_id'], row['text']) for row in rows], ensure_ascii=False)
    return hashlib.sha256(material.encode('utf-8')).hexdigest()


def ingest(files: list[tuple[str, bytes]], strategy: str, size: int, overlap: int,
           root: Path = Path('data/indexes')) -> tuple[list[Page], list[Chunk], HybridSearch, Path]:
    if not files:
        raise ValueError('Vui lòng tải ít nhất một PDF.')
    key = corpus_key(files, strategy, size, overlap)
    directory = root / key
    meta_path = directory / 'snapshot.json'
    index_path = directory / 'vectors.faiss'
    if meta_path.is_file() and index_path.is_file():
        saved = json.loads(meta_path.read_text(encoding='utf-8'))
        if (saved.get('manifest', {}).get('key') == key
                and saved['manifest'].get('schema') == 3
                and saved['manifest'].get('chunk_digest') == _chunk_digest(saved['chunks'])
                and saved['manifest'].get('index_digest') == _file_digest(index_path)):
            pages = [Page(**row) for row in saved['pages']]
            chunks = [Chunk(**row) for row in saved['chunks']]
            return pages, chunks, HybridSearch(chunks, index_path=index_path), directory

    pages: list[Page] = []
    registry = []
    for name, content in sorted(files, key=lambda pair: (pair[0], hashlib.sha256(pair[1]).hexdigest())):
        extracted = read_pdf(content, name)
        pages.extend(extracted)
        registry.append({'source': name, 'document_id': extracted[0].document_id,
                         'sha256': hashlib.sha256(content).hexdigest(), 'pages': len(extracted)})
    chunks = make_chunks(pages, strategy, size, overlap)
    searcher = HybridSearch(chunks)
    manifest = {'key': key, 'schema': 3, 'chunk_digest': _chunk_digest([asdict(c) for c in chunks]), 'created_at': datetime.now(timezone.utc).isoformat(),
                'strategy': strategy, 'size': size, 'overlap': overlap,
                'embedding_model': EMBEDDING_MODEL, 'documents': registry,
                'page_count': len(pages), 'chunk_count': len(chunks)}
    directory.mkdir(parents=True, exist_ok=True)
    searcher.save_index(index_path)
    manifest['index_digest'] = _file_digest(index_path)
    temp = directory / 'snapshot.tmp'
    temp.write_text(json.dumps({'manifest': manifest, 'pages': [asdict(p) for p in pages],
                                'chunks': [asdict(c) for c in chunks]}, ensure_ascii=False), encoding='utf-8')
    temp.replace(meta_path)
    return pages, chunks, searcher, directory
