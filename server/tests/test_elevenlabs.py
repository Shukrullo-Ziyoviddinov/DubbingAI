import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr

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
    rows = [dict(voice_id=k, name=k, labels={'gender':g,'language':'uz'}, preview_url='https://example.org/'+k+'.mp3')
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
        if url.endswith('/v1/shared-voices'):
            return el.httpx.Response(200, json={'voices':[]})
        assert method == 'GET' and url.endswith('/v2/voices')
        more = 'next_page_token' not in opts['params']
        gender = 'male' if more else 'female'
        return el.httpx.Response(200, json={'voices':[dict(voice_id=gender, name=gender,
            labels={'gender':gender,'language':'uz'})], 'has_more':more, 'next_page_token':'page2'})
    monkeypatch.setattr(el.httpx.Client, 'request', call)
    job = JobInput(ttsProvider='elevenlabs', elevenlabsVoices={'female':['female']})
    result = el.cast([dict(id='A',gender='female'),dict(id='B',gender='male')], {}, job.elevenlabsVoices)
    assert result['A']['voice'] == 'female' and result['B']['voice'] == 'male'
    assert result['A']['model'] == 'eleven_v4_turbo'


def test_uzbek_library_merges_pages_without_foreign_voices(monkeypatch):
    def send(client, method, path, params):
        assert method == 'GET'
        if path == '/v2/voices':
            rows = [dict(voice_id='saved', name='Saved', labels=dict(language='uz-UZ', gender='male')),
                    dict(voice_id='en', name='Other', labels=dict(language='en', gender='female'),
                         verified_languages=[dict(language='uz')])]
            return el.httpx.Response(200,json={'voices':rows})
        assert params['language'] == 'uz'
        page = params['page']
        rows = [[dict(voice_id='saved', name='Duplicate', language='uz', gender='male'),
                 dict(voice_id='be8NaFhayAGetAu9Itv2',name='Laylo',language='uz',gender='')],
                [dict(voice_id='AgD9yC0DyOI1g9AP3l45',name='Javohir',language='uz',gender='female'),
                 dict(voice_id='blocked',name='Blocked',language='uz',add_blocked_reason='unavailable'),
                 dict(voice_id='other',name='Other',language='ru',gender='male')]][page]
        return el.httpx.Response(200,json={'voices':rows, 'has_more':page==0})
    monkeypatch.setattr(el, 'send', send)
    el.save_enabled(['en', 'be8NaFhayAGetAu9Itv2'])
    assert [(v['style'],v['gender']) for v in el.catalog(admin=True).values()] == [
        ('Saved','male'), ('Laylo','female'), ('Javohir','male')]
    assert list(el.catalog()) == ['be8NaFhayAGetAu9Itv2']


def test_stream_and_retry(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path)
    monkeypatch.setattr(el.settings, 'elevenlabs_api_key', SecretStr('unit-test'))
    monkeypatch.setattr(el.settings, 'tts_verification', 'off')
    sent = []
    pcm = (np.sin(np.arange(24000)*.07)*4000).astype('<i2').tobytes()
    def call(self, method, url, **opts):
        assert method == 'POST' and '/v1/text-to-speech/' in url
        assert opts['params']['output_format'] == 'pcm_24000'
        payload = opts['json']
        assert payload['model_id'] == 'eleven_v4_turbo'
        assert payload['language_code'] == 'uz'
        assert payload['voice_settings'] == {'stability':.5, 'similarity_boost':.75}
        assert 'previous_text' not in payload and 'next_text' not in payload
        sent.append(payload)
        return el.httpx.Response(200,content=pcm,headers={'content-type':'audio/pcm'})
    monkeypatch.setattr(el.httpx.Client, 'request', call)
    ctx = SimpleNamespace(doc=dict(ttsProvider='elevenlabs',voiceAssignments={
        s:dict(voice=s, model=el.MODEL) for s in ('SPK_1','SPK_2')}),
        report=lambda n:None, check_stop=lambda:None)
    path = root/'input/video.mp4'
    assert tts.synthesize(path, ctx)['generatedCount'] == 2
    assert len(sent) == 2
    texts = [m['text'] for m in sent]
    assert any('[shouts, excited]' in text for text in texts)
    with wave.open(str(root/'tts/seg_001.wav')) as wav:
        assert wav.getframerate() == 24000 and wav.readframes(24000) == pcm
    assert tts.synthesize(path,ctx)['cachedCount'] == 2 and len(sent) == 2
    f = root/'translated/dialogue_uz.json'
    script = json.loads(f.read_text())
    script['segments'][0]['takeRevision'] = 1
    f.write_text(json.dumps(script))
    assert tts.synthesize(path,ctx)['generatedCount'] == 1 and len(sent) == 3
    assert 'unit-test' not in (root/'tts/manifest.json').read_text()


def test_stream_failure_never_exposes_secret_or_retries(monkeypatch):
    monkeypatch.setattr(el.settings,'elevenlabs_api_key',SecretStr('secret-key'))
    sent = []
    def fail(*args,**kwargs):
        sent.append(1)
        return el.httpx.Response(500, text='secret-key')
    monkeypatch.setattr(el.httpx.Client,'request',fail)
    with pytest.raises(el.ElevenError) as err:
        el.stream_audio('id', {'text':'Salom'}, lambda: None)
    assert 'secret-key' not in str(err.value) and len(sent)==1


def test_neighbor_context():
    a = dict(start=0,end=1,text='[sad] Buni',speakerIds=['a'])
    b = dict(start=1.3,end=2,text='sira',speakerIds=['a'])
    c = dict(start=3,end=4,text='Hotorin',speakerIds=['a'])
    assert el.dialogue_context(b,(a,c)) == {'previous_text':'Buni','next_text':'Hotorin'}
    assert not el.dialogue_context(b,(dict(a,speakerIds=['b']),dict(c,start=5)))
    assert not el.dialogue_context(dict(b,speakerIds=['UNKNOWN']),(a,c))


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
