"""RAG boundary tests; fake Gemini transport, no credentials or model downloads."""
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from studyrag.generation import ABSTAIN
from studyrag.chunking import make_chunks
from studyrag.documents import Page
from studyrag.generation import (GenerationError, GeminiGenerator, build_context,
                                InvalidResponseError, parse_response, serialize_context)
from studyrag.pipeline import StudyRAG
from studyrag.search import Hit


def hits():
    return [Hit(chunk, 0.03) for chunk in make_chunks([
        Page('doc', 'lecture.pdf', 2, 'Feature là thuộc tính mô tả đối tượng.'),
        Page('doc', 'lecture.pdf', 3, 'Classifier ánh xạ đặc trưng vào nhãn lớp.'),
    ])]


def payload(**changes):
    data = {'status': 'answered', 'answer': 'Feature mô tả đối tượng. [S1]',
            'source_ids': ['S1']}
    return json.dumps(data | changes)


def test_context_is_bounded_deduplicated_and_traceable():
    found = hits()
    context = build_context(found + found, max_chars=256)
    assert len(context) == 1
    assert len(serialize_context(context)) <= 256
    assert context[0].chunk_id == found[0].chunk.chunk_id
    assert context[0].page == 2
    assert context[0].text == found[0].chunk.text


def test_valid_output_and_abstention():
    context = build_context(hits())
    result = parse_response(payload(), context)
    assert result['sources'][0]['page'] == 2
    assert parse_response(payload(status='insufficient_evidence', source_ids=[]),
                          context)['answer'] == ABSTAIN


@pytest.mark.parametrize('raw', [None, '', 'not json', '[]', '{}',
    payload(source_ids=['S99']), payload(answer='Không có dẫn nguồn'),
    payload(answer='Sai nguồn. [S2]'), payload(source_ids='S1'),
    payload(status='other'), payload(answer=''), payload(source_ids=[{}]),
])
def test_bad_output_is_not_presented_as_an_answer(raw):
    with pytest.raises(GenerationError):
        parse_response(raw, build_context(hits()))


def test_no_context_does_not_require_key_and_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    generator = GeminiGenerator()
    assert generator.generate('Q', [])['status'] == 'insufficient_evidence'
    with pytest.raises(GenerationError, match='GEMINI_API_KEY'):
        generator.generate('Q', build_context(hits()))


def fake_sdk(monkeypatch, generate):
    observed = {}

    class Client:
        def __init__(self, **kwargs):
            observed['client'] = kwargs
            self.models = SimpleNamespace(generate_content=generate)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            observed['closed'] = True

    google = ModuleType('google')
    google.genai = SimpleNamespace(Client=Client)
    monkeypatch.setitem(sys.modules, 'google', google)
    return observed


def test_default_pipeline_passes_retrieval_context_to_gemini(monkeypatch):
    found = hits()
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=payload())

    observed = fake_sdk(monkeypatch, generate)
    monkeypatch.setenv('GEMINI_API_KEY', 'test-key')

    class Search:
        def search(self, question, **kwargs):
            return found

    rag = StudyRAG([], searcher=Search())
    result = rag.ask('Feature là gì?')
    sent = json.loads(calls[0]['contents'])
    assert sent['question'] == 'Feature là gì?'
    assert sent['context'][0]['text'] == found[0].chunk.text
    assert calls[0]['config']['response_mime_type'] == 'application/json'
    assert result['answer_mode'] == 'gemini'
    assert result['sources'][0]['chunk_id'] == found[0].chunk.chunk_id
    assert result['verified_evidence'] == []  # cited does not mean fact-checked
    assert observed['closed']
    assert rag.ask('   ')['status'] == 'insufficient_evidence'
    assert len(calls) == 1


@pytest.mark.parametrize('code', [400, 403, 404, 429, 503])
def test_api_errors_are_safe_and_close_client(monkeypatch, code):
    def generate(**kwargs):
        error = RuntimeError('secret-key and sensitive API response')
        error.code = code
        raise error

    observed = fake_sdk(monkeypatch, generate)
    with pytest.raises(GenerationError) as error:
        GeminiGenerator(api_key='test-key').generate('Q', build_context(hits()))
    assert 'secret-key' not in str(error.value)
    assert observed['closed']


def test_real_google_sdk_serializes_request_and_parses_response(monkeypatch):
    """Exercise installed SDK, intercept HTTP before any network call."""
    import httpx
    from google import genai

    original_client = genai.Client
    requests = []

    def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body['generationConfig']['responseMimeType'] == 'application/json'
        assert body['generationConfig']['responseSchema']['required']
        assert 'Feature' in body['contents'][0]['parts'][0]['text']
        return httpx.Response(200, json={
            'candidates': [{'content': {'role': 'model', 'parts': [{'text': payload()}]},
                            'finishReason': 'STOP'}],
        })

    def client(*, api_key, http_options):
        return original_client(api_key=api_key, http_options={
            **http_options, 'client_args': {'transport': httpx.MockTransport(handle)},
        })

    monkeypatch.setattr(genai, 'Client', client)
    result = GeminiGenerator(api_key='test-key').generate('Feature là gì?', build_context(hits()))
    assert result['status'] == 'answered'
    assert len(requests) == 1


def test_grouped_citations_and_json_fences_preserve_source_identity():
    raw = payload(answer='Hai khái niệm. [S1, S2]', source_ids=['S1', 'S2'])
    result = parse_response('```json\n' + raw + '\n```', build_context(hits()))
    assert result['answer'].endswith('[S1] [S2]')
    assert [s['page'] for s in result['sources']] == [2, 3]
    with pytest.raises(InvalidResponseError, match='không có trong context'):
        parse_response(payload(answer='Sai nguồn. [S1, S99]'), build_context(hits()))


@pytest.mark.parametrize('failure,code', [(None, 'empty_response'),
    ('{', 'invalid_json'), (payload(source_ids=['S99']), 'unknown_source'),
    (payload(answer='Thiếu trích dẫn'), 'citation_mismatch')])
def test_invalid_response_retries_once_then_succeeds(monkeypatch, failure, code):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=failure if len(calls) == 1 else payload())

    observed = fake_sdk(monkeypatch, generate)
    result = GeminiGenerator(api_key='test-key').generate('Q', build_context(hits()))
    assert result['generation_attempts'] == 2
    assert code in calls[1]['config']['system_instruction']
    assert calls[0]['config']['response_schema']['properties']['source_ids']['items']['enum'] == ['S1', 'S2']
    assert observed['closed']


def test_retry_is_bounded_and_does_not_mask_invalid_sources(monkeypatch):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=payload(source_ids=['S99']))

    observed = fake_sdk(monkeypatch, generate)
    with pytest.raises(InvalidResponseError) as error:
        GeminiGenerator(api_key='test-key').generate('Q', build_context(hits()))
    assert error.value.code == 'unknown_source'
    assert len(calls) == 2 and observed['closed']


def test_truncated_response_retries_with_larger_output_budget(monkeypatch):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        reason = 'MAX_TOKENS' if len(calls) == 1 else 'STOP'
        return SimpleNamespace(text=payload(), candidates=[SimpleNamespace(finish_reason=reason)])

    fake_sdk(monkeypatch, generate)
    result = GeminiGenerator(api_key='test-key').generate('Q', build_context(hits()))
    assert result['generation_attempts'] == 2
    assert calls[1]['config']['max_output_tokens'] > calls[0]['config']['max_output_tokens']


def test_policy_block_is_not_retried(monkeypatch):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason='SAFETY')])

    fake_sdk(monkeypatch, generate)
    with pytest.raises(GenerationError) as error:
        GeminiGenerator(api_key='test-key').generate('Q', build_context(hits()))
    assert error.value.code == 'blocked_response' and len(calls) == 1
