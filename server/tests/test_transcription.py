import json
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import pytest
from app.services import transcription as t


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
