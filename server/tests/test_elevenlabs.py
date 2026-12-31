import base64
import json
import wave
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr
from websockets.sync import client

from app.services import elevenlabs_tts as el, tts
from app.schemas.job import JobInput
from test_navoiy_tts import _setup_workspace


@pytest.fixture(autouse=True)
def isolated_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(el, 'SELECTION', tmp_path / 'elevenlabs.json')


def test_admin_preview_and_public_selection(monkeypatch):
    from app.api import voices
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(voices.router)
    monkeypatch.setattr(el.settings, 'admin_password', SecretStr('test-password'))
    rows = [dict(voice_id=k, name=k, labels={'gender':g}, preview_url='https://example.org/'+k+'.mp3')
            for k,g in [('a','male'), ('b','female'), ('c','male'), ('d','neutral')]]
    monkeypatch.setattr(el, 'send', lambda *a, **kw: el.httpx.Response(200,json={'voices':rows}))
    with TestClient(app) as c:
        path = '/api/admin/elevenlabs/voices'
        auth = {'X-Admin-Password':'test-password'}
        assert c.get(path).status_code == 401
        assert c.put(path+'/enabled',json={'voiceIds':[]}).status_code == 401
        assert c.put(path+'/enabled',headers=auth,json={'voiceIds':['a','b']}).status_code == 200
        all_rows = c.get(path,headers=auth).json()['voices']
        assert [v['enabled'] for v in all_rows] == [True,True,False,False]
        assert all_rows[-1]['gender'] == 'neutral'
        public = c.get('/api/voices?provider=elevenlabs').json()['voices']
        assert [v['name'] for v in public] == ['a','b']
        assert public[1]['audioUrl'].endswith('b.mp3')
        assert c.put(path+'/enabled',headers=auth,json={'voiceIds':['missing']}).status_code == 422
        assert el.cast([dict(id='s',gender='male')],{}, {})['s']['voice']=='a'
        el.save_enabled([])
        assert not el.catalog()


def test_catalog_and_cast(monkeypatch):
    monkeypatch.setattr(el.settings, 'elevenlabs_api_key', SecretStr(''))
    with pytest.raises(el.ElevenError):
        el.headers()
    monkeypatch.setattr(el.settings, 'elevenlabs_api_key', SecretStr('unit-test'))
    def call(self, method, url, **opts):
        assert method == 'GET' and url.endswith('/v2/voices')
        more = 'next_page_token' not in opts['params']
        gender = 'male' if more else 'female'
        return el.httpx.Response(200, json={'voices':[dict(voice_id=gender, name=gender,
            labels={'gender':gender})], 'has_more':more, 'next_page_token':'page2'})
    monkeypatch.setattr(el.httpx.Client, 'request', call)
    job = JobInput(ttsProvider='elevenlabs', elevenlabsVoices={'female':['female']})
    result = el.cast([dict(id='A',gender='female'),dict(id='B',gender='male')], {}, job.elevenlabsVoices)
    assert result['A']['voice'] == 'female' and result['B']['voice'] == 'male'
    assert result['A']['model'] == 'eleven_v4_turbo'


def test_stream_and_retry(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path)
    monkeypatch.setattr(el.settings, 'elevenlabs_api_key', SecretStr('unit-test'))
    monkeypatch.setattr(el.settings, 'tts_verification', 'off')
    sent = []
    pcm = (np.sin(np.arange(24000)*.07)*4000).astype('<i2').tobytes()
    def connect(url, **opts):
        assert 'text-to-dialogue/stream-input?model_id=eleven_v4_turbo&language_code=uz' in url
        assert 'pcm_24000' in url
        replies = iter([json.dumps({'audio':base64.b64encode(part).decode()})
                        for part in (pcm[:16000],pcm[16000:])] + ['{"is_final":true}'])
        return nullcontext(SimpleNamespace(send=lambda s:sent.append(json.loads(s)),
                                           recv=lambda timeout:next(replies)))
    monkeypatch.setattr(client, 'connect', connect)
    ctx = SimpleNamespace(doc=dict(ttsProvider='elevenlabs',voiceAssignments={
        s:dict(voice=s, model=el.MODEL) for s in ('SPK_1','SPK_2')}),
        report=lambda n:None, check_stop=lambda:None)
    path = root/'input/video.mp4'
    assert tts.synthesize(path, ctx)['generatedCount'] == 2
    assert len(sent) == 6
    texts = [m['inputs'][0]['text'] for m in sent if 'inputs' in m]
    assert any('[excited]' in text for text in texts)
    with wave.open(str(root/'tts/seg_001.wav')) as wav:
        assert wav.getframerate() == 24000 and wav.readframes(24000) == pcm
    assert tts.synthesize(path,ctx)['cachedCount'] == 2 and len(sent) == 6
    f = root/'translated/dialogue_uz.json'
    script = json.loads(f.read_text())
    script['segments'][0]['takeRevision'] = 1
    f.write_text(json.dumps(script))
    assert tts.synthesize(path,ctx)['generatedCount'] == 1 and len(sent) == 9
    assert 'unit-test' not in (root/'tts/manifest.json').read_text()


def test_stream_failure_never_exposes_secret_or_retries(monkeypatch):
    monkeypatch.setattr(el.settings,'elevenlabs_api_key',SecretStr('secret-key'))
    sent = []
    ws = SimpleNamespace(send=sent.append, recv=lambda timeout:'{"error":"secret-key"}')
    monkeypatch.setattr(client,'connect',lambda *a,**k:nullcontext(ws))
    with pytest.raises(el.ElevenError) as err:
        el.stream_audio('id', 'Salom', lambda: None)
    assert 'secret-key' not in str(err.value) and len(sent)==3


def test_paid_audio_survives_interrupted_publication(monkeypatch, tmp_path):
    root = _setup_workspace(tmp_path)
    (root/'tts').mkdir()
    calls = []
    pcm = (np.sin(np.arange(24000)*.07)*4000).astype('<i2').tobytes()
    monkeypatch.setattr(el, 'stream_audio', lambda *a: calls.append(a[0]) or pcm)
    request = SimpleNamespace(root=root, model=el.MODEL, voice='v1', verification=('off',),
        context=SimpleNamespace(check_stop=lambda:None), segment={'id':'one','text':'Salom.'},
        performance={'targetSeconds':1,'emotion':'sadness'})
    raw, meta = el.prepare(request)[2]()
    assert el.prepare(request)[2]()[0] == raw and calls == ['v1']
    request.performance['emotion'] = 'excited'
    el.prepare(request)[2]()
    assert len(calls) == 2
