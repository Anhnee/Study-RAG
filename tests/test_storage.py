"""Persistence tests using a small search stub; do not download models."""
import json
from pathlib import Path
from studyrag import storage
from studyrag.documents import Page


class FakeSearch:
    built = 0
    def __init__(self, chunks, index_path=None):
        self.chunks = chunks
        if index_path is None:
            FakeSearch.built += 1
        elif not Path(index_path).is_file():
            raise AssertionError('Missing persisted index')

    def save_index(self, path):
        path.write_bytes(b'FAISS-placeholder')


def test_ingest_reuses_persisted_index(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'HybridSearch', FakeSearch)
    monkeypatch.setattr(storage, 'read_pdf', lambda data, name: [Page('sha', name, 1, 'Feature là một thuộc tính số mô tả đối tượng.')])
    FakeSearch.built = 0
    pdfs = [('lesson.pdf', b'%PDF-demo')]
    a = storage.ingest(pdfs, 'recursive', 120, 20, tmp_path)
    b = storage.ingest(pdfs, 'recursive', 120, 20, tmp_path)
    assert FakeSearch.built == 1
    assert a[3] == b[3]
    manifest = json.loads((a[3] / 'snapshot.json').read_text(encoding='utf-8'))['manifest']
    assert manifest['chunk_count'] == len(a[1])
    assert manifest['documents'][0]['source'] == 'lesson.pdf'


def test_corpus_identity_changes_for_new_upload():
    a = storage.corpus_key([('a.pdf', b'one')], 'fixed', 500, 50)
    b = storage.corpus_key([('a.pdf', b'two')], 'fixed', 500, 50)
    c = storage.corpus_key([('a.pdf', b'one')], 'recursive', 500, 50)
    assert len({a, b, c}) == 3


def test_corpus_input_order_is_stable(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'HybridSearch', FakeSearch)
    monkeypatch.setattr(storage, 'read_pdf', lambda data, name: [Page(data.hex(), name, 1, f'Nội dung tài liệu {name} đủ dài để kiểm tra.')])
    files = [('z.pdf', b'%PDF-z'), ('a.pdf', b'%PDF-a')]
    first = storage.ingest(files, 'recursive', 120, 20, tmp_path)
    second = storage.ingest(list(reversed(files)), 'recursive', 120, 20, tmp_path)
    assert [c.chunk_id for c in first[1]] == [c.chunk_id for c in second[1]]
    assert [p.source for p in first[0]] == ['a.pdf', 'z.pdf']


def test_corrupted_index_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'HybridSearch', FakeSearch)
    monkeypatch.setattr(storage, 'read_pdf', lambda data, name: [Page('sha', name, 1, 'Định nghĩa đủ dài để sử dụng làm dữ liệu giả lập.')])
    FakeSearch.built = 0
    data = [('doc.pdf', b'%PDF-test')]
    result = storage.ingest(data, 'recursive', 120, 20, tmp_path)
    (result[3] / 'vectors.faiss').write_bytes(b'broken-index')
    storage.ingest(data, 'recursive', 120, 20, tmp_path)
    assert FakeSearch.built == 2
