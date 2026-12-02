"""A failed Gemini question must not discard retrieval or later questions."""
import csv
import sys
from types import SimpleNamespace

from evaluation import evaluate_retrieval as evaluation
from studyrag import generation, pipeline
from studyrag.chunking import make_chunks
from studyrag.documents import Page
from studyrag.search import Hit


def test_generation_failure_is_checkpointed_and_later_questions_continue(tmp_path, monkeypatch):
    pdf = tmp_path / 'test.pdf'
    pdf.write_bytes(b'%PDF-placeholder')
    page = Page('doc', 'test.pdf', 1, 'Nội dung tài liệu thử nghiệm đủ để kiểm tra.')
    chunks = make_chunks([page])
    rag = SimpleNamespace(pages=[page], chunks=chunks,
                          searcher=SimpleNamespace(search=lambda *a, **kw: [Hit(chunks[0], 0.03)]))
    monkeypatch.setattr(pipeline.StudyRAG, 'from_files', lambda *a, **kw: rag)
    monkeypatch.setattr(evaluation, '_xlsx_rows', lambda path: [
        {'A': f'Q0{i}', 'C': f'Câu {i}', 'D': '1'} for i in range(1, 4)])

    class Generator:
        def generate(self, question, context):
            if question == 'Câu 2':
                raise generation.InvalidResponseError('ID nguồn không hợp lệ.', 'unknown_source')
            if question == 'Câu 3':
                # Earlier results already exist before the batch finishes.
                with (tmp_path / 'fixed_summary.csv').open(encoding='utf-8-sig') as file:
                    assert len(list(csv.DictReader(file))) == 2
            return {'answer': 'Trả lời [S1]', 'status': 'answered', 'sources': [{'page': 1}]}

    monkeypatch.setattr(generation, 'GeminiGenerator', Generator)
    monkeypatch.setattr(sys, 'argv', ['evaluate_retrieval', '--strategy', 'fixed',
                                    '--pdf', str(pdf), '--output-dir', str(tmp_path)])
    evaluation.main()
    with (tmp_path / 'fixed_summary.csv').open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    assert [row['answer_status'] for row in rows] == ['answered', 'generation_error', 'answered']
    assert rows[1]['answer'] == '' and rows[1]['error_code'] == 'unknown_source'
    assert rows[1]['page_hit_at_3'] == '1'
    with (tmp_path / 'fixed_top3.csv').open(encoding='utf-8-sig') as file:
        assert len(list(csv.DictReader(file))) == 3
