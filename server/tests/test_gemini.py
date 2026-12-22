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
