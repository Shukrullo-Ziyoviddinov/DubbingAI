import json
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import pytest
from app.services.emotion_analysis import analyze,Analysis,validate_result


def performance():
    return dict(segmentId='a',emotion='surprise',delivery=['whispering'],speed='slow',intensity='low',
        events=[dict(kind='breath',start=.1,end=.2)],instruction='Past ovozda, hayrat bilan ayting.',
        uncertain=True,evidence='Ovoz past, nafas eshitiladi.')


def test_reject_missing_ids():
    with pytest.raises(ValueError):
        validate_result(Analysis(performances=[]),[{'id':'a'}],0,2)
    bad=performance()
    bad['events'][0]['end']=9
    with pytest.raises(ValueError):
        validate_result(Analysis(performances=[bad]),[{'id':'a'}],0,2)


def test_breath_belongs_to_its_own_turn():
    from app.services.emotion_analysis import Event, _event_in_turn
    seg = dict(start=48.0, end=53.6)
    for a in (48.7, 18.7, 0.7):
        ev = _event_in_turn(Event(kind='breath', start=a, end=a+.4), seg, 30.0)
        assert ev.start == pytest.approx(18.7)
        assert ev.end == pytest.approx(19.1)
    assert _event_in_turn(Event(kind='pause', start=7.9, end=8.1), seg, 30.0) is None


def test_multimodal_payload_and_output(tmp_path):
    for folder in ('transcripts','frames','audio/original'):
        (tmp_path/folder).mkdir(parents=True,exist_ok=True)
    sf.write(tmp_path/'audio/original/a.wav',np.ones(32000)*.1,16000)
    segment=dict(id='a',text='Nima?',start=.5,end=1.5)
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps({'segments':[segment]}))
    (tmp_path/'frames/image.jpg').write_bytes(b'test-image')
    (tmp_path/'frames/manifest.json').write_text(json.dumps({'frames':[
        dict(file='frames/image.jpg',references=[dict(time=1,segmentIds=['a'])])]}))
    def generate(root,model,payload,**kwargs):
        parts=payload['contents'][0]['parts']
        assert parts[1]['inlineData']['mimeType']=='audio/wav'
        assert parts[-1]['inlineData']['mimeType']=='image/jpeg'
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[
            {'text':json.dumps({'performances':[performance()]})}]}}]}
    context=SimpleNamespace(results={'extracting_audio':{'output':{'parts':[{'file':'a.wav'}]}}},
        generate=generate,check_stop=lambda:None,report=lambda n:None)
    result=analyze(tmp_path/'input/video.mp4',context)
    saved=json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert result['segmentCount']==1 and result['uncertainCount']==1
    assert saved['performances'][0]['delivery']==['whispering']
