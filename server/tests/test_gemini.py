import json
import httpx
import pytest
from app.core.config import settings
from app.services import gemini_client as ai

MODEL = 'gemini-3.5-flash-lite'
PAYLOAD = {'contents':[{'parts':[{'text':'test'}]}]}


def gateway(tmp_path, monkeypatch, handler):
    from pydantic import SecretStr
    monkeypatch.setattr(settings, 'gemini_api_key', SecretStr('test-secret'))
    monkeypatch.setattr(settings, 'gemini_min_interval_seconds', 0)
    monkeypatch.setattr(settings, 'gemini_free_project_confirmed', True)
    return ai.GeminiClient(tmp_path, http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _:None)


def test_price_and_cache(tmp_path, monkeypatch):
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json={'candidates':[], 'usageMetadata':{
            'promptTokenCount':1000,'cachedContentTokenCount':100,'candidatesTokenCount':200,'thoughtsTokenCount':50}})
    client=gateway(tmp_path,monkeypatch,handler)
    try:
        result=client.generate(MODEL,PAYLOAD,estimated_usage={'input':1000,'output':250},audio_seconds=30)
        assert client.generate(MODEL,PAYLOAD)==result
        assert len(calls)==1
        assert client.summary()['tariffEquivalentCost']==pytest.approx(.000898)
        assert client.summary()['actualCost'] is None
        assert client.summary()['audioSeconds']==30
    finally: client.close()
    client=gateway(tmp_path,monkeypatch,handler)
    try:
        client.generate(MODEL,PAYLOAD)
        assert len(calls)==1
    finally: client.close()


def test_retry(tmp_path,monkeypatch):
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(429 if len(calls)<3 else 200,json={'usageMetadata':{'promptTokenCount':1}})
    client=gateway(tmp_path,monkeypatch,handler)
    try:
        with pytest.raises(ai.AIError):
            client.generate(MODEL,PAYLOAD)
        assert len(calls)==1
    finally: client.close()


def test_timeout_is_not_rebilled(tmp_path,monkeypatch):
    calls=[]
    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout('secret')
    client=gateway(tmp_path,monkeypatch,handler)
    try:
        for _ in range(2):
            with pytest.raises(ai.AIError) as err: client.generate(MODEL,PAYLOAD)
            assert 'secret' not in str(err.value)
        assert len(calls)==1 and client.summary()['actualCost'] is None
    finally: client.close()


def test_missing_usage_and_unknown_tariff():
    assert ai.cost('missing',{'input':10}) is None
    assert ai.usage_from({},MODEL) is None
    assert ai.cost('gemini-2.5-flash-preview-tts',{'input':1000000,'audio_output':1000000})==10.5


def test_take_variants_are_local_and_idempotent(tmp_path, monkeypatch):
    import json
    calls = []
    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={'result': len(calls)})
    client = gateway(tmp_path, monkeypatch, respond)
    try:
        assert client.generate(MODEL, PAYLOAD)['result'] == 1
        for _ in range(2):
            assert client.generate(MODEL, PAYLOAD, cache_variant='tts/a/1')['result'] == 2
        assert calls == [PAYLOAD, PAYLOAD]
    finally:
        client.close()


def test_bounded_concurrent_calls_preserve_order_and_deduplicate(tmp_path, monkeypatch):
    import threading
    from pydantic import SecretStr
    monkeypatch.setattr(settings, 'gemini_min_interval_seconds', 0)
    monkeypatch.setattr(settings, 'gemini_api_key', SecretStr('test-secret'))
    monkeypatch.setattr(settings, 'gemini_free_project_confirmed', True)
    calls = []
    barrier = threading.Barrier(2, timeout=10)
    released = threading.Event()

    def handler(req):
        name = json.loads(req.content)['name']
        calls.append(name)
        barrier.wait()
        if name == 'a':
            assert released.wait(5)
        else:
            released.set()
        return httpx.Response(200, json={'name': name})

    def request(name):
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            client = ai.GeminiClient(tmp_path, http=http)
            try:
                return client.generate(MODEL, {'name': name})['name']
            finally:
                client.close()

    items = ['a', 'b', 'a']
    assert list(ai.ordered_requests(items, request, lambda: None, workers=3)) == items
    assert sorted(calls) == ['a', 'b']


def test_parallel_limit_stops_waiting_requests(tmp_path, monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(settings, 'gemini_min_interval_seconds', .2)
    monkeypatch.setattr(settings, 'gemini_api_key', SecretStr('test-secret'))
    monkeypatch.setattr(settings, 'gemini_free_project_confirmed', True)
    calls = []
    def handler(req):
        calls.append(1)
        return httpx.Response(429)
    def request(index):
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            client = ai.GeminiClient(tmp_path, http=http)
            try:
                return client.generate(MODEL, {'item': index})
            finally:
                client.close()
    with pytest.raises(ai.AIError):
        list(ai.ordered_requests(range(5), request, lambda: None, workers=3))
    assert calls == [1]
    assert request_limit_rows(tmp_path) == 0


def request_limit_rows(tmp_path):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(tmp_path / 'ai_usage.sqlite')) as db:
        return db.execute('select count(*) from calls').fetchone()[0]
