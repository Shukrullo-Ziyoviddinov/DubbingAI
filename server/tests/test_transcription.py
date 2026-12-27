import json
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import pytest
from app.services import transcription as t


@pytest.fixture(autouse=True)
def isolate_primary_pass(monkeypatch):
    monkeypatch.setattr(t.settings, 'transcript_audit', 'off')


def response(segments):
    return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps({'language':'uz','segments':segments})}]}}]}


def test_validation():
    with pytest.raises(ValueError):
        t.parse_response(response([dict(start=3,end=2,text='a',language='uz',uncertain=False)]),5)
    with pytest.raises(ValueError): t.parse_response({},5)


def test_timeline_and_silence(tmp_path,monkeypatch):
    monkeypatch.setattr(t,'WINDOW',2)
    monkeypatch.setattr(t,'CONTEXT',0)
    (tmp_path/'stems').mkdir()
    sf.write(tmp_path/'stems/a.wav',np.ones(64000)*.1,16000)
    sf.write(tmp_path/'stems/b.wav',np.zeros(32000),16000)
    calls=[]
    def generate(*args,**kwargs):
        calls.append(kwargs['audio_seconds'])
        return response([dict(start=.2,end=1.5,text='Salom',language='uz',uncertain=False)])
    ctx=SimpleNamespace(results={'separating_dialogue':{'output':{'parts':[{'dialogue':'a.wav'},{'dialogue':'b.wav'}]}}},
        doc={'sourceLanguage':'auto'},generate=generate,check_stop=lambda:None,report=lambda n:None)
    result=t.transcribe(tmp_path/'input/video.mp4',ctx)
    saved=json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert result['segmentCount']==2 and calls==[2,2]
    assert saved['segments'][1]['start']==2.2
    assert saved['noDialogueIntervals'][-1]=={'start':3.5,'end':6.0}


def test_recover_short_question_in_context_only_once(tmp_path, monkeypatch):
    monkeypatch.setattr(t, 'WINDOW', 3)
    monkeypatch.setattr(t, 'CONTEXT', 1)
    (tmp_path/'stems').mkdir()
    sf.write(tmp_path/'stems/a.wav', np.ones(96000)*.1, 16000)
    results = iter([
        response([dict(start=2.1,end=2.5,text='Yo‘q.',language='uz',uncertain=False)]),
        response([dict(start=.1,end=.5,text='Yo‘q!',language='uz',uncertain=False),
                  dict(start=.65,end=.95,text='Menmi?',language='uz',uncertain=False)]),
    ])
    ctx = SimpleNamespace(results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'a.wav'}]}}},
                          doc={}, generate=lambda *a, **k: next(results), check_stop=lambda:None, report=lambda n:None)
    result = t.transcribe(tmp_path/'input/video.mp4',ctx)
    saved = json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert [s['text'] for s in saved['segments']] == ['Yo‘q.', 'Menmi?']
    assert saved['segments'][1]['uncertain']
