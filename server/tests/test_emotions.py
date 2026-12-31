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


@pytest.mark.parametrize('persistent', [False, True])
def test_recover_only_missing_performances(tmp_path, persistent):
    from app.services.emotion_analysis import IncompleteEmotionAnalysis
    for folder in ('transcripts', 'frames', 'audio/original'):
        (tmp_path/folder).mkdir(parents=True, exist_ok=True)
    sf.write(tmp_path/'audio/original/a.wav', np.zeros(21*16000), 16000)
    segments = [dict(id=str(i), start=2*i+.5, end=2*i+1.5, text='Salom') for i in range(10)]
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps(dict(segments=segments)))
    (tmp_path/'frames/manifest.json').write_text('{"frames":[]}')
    calls = []

    def generate(root, model, payload, **options):
        prompt = payload['contents'][0]['parts'][0]['text']
        ids = [s['id'] for s in json.loads(prompt.split('Dialogue: ')[-1])]
        calls.append(ids)
        if len(calls) == 1:
            ids = ids[:2]
        elif len(calls) == 2:
            ids = ids + ['3']  # conflicting duplicate, retry only this one
        elif len(calls) == 3:
            assert options['cache_variant'] == 'emotion-repair-retry'
            if persistent:
                ids = []
        data = dict(performances=[dict(performance(), segmentId=sid,
            events=[dict(kind='pause', start=.65, end=.85)]) for sid in reversed(ids)])
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(data)}]}}]}

    ctx = SimpleNamespace(doc={'queuedAt':'retry'}, generate=generate, report=lambda n:None,
        check_stop=lambda:None, results={'extracting_audio':{'output':{'parts':[{'file':'a.wav'}]}}})
    final = tmp_path/'transcripts/emotions.json'
    if persistent:
        with pytest.raises(IncompleteEmotionAnalysis):
            analyze(tmp_path/'input/video.mp4', ctx)
        assert len(calls) == 3 and not final.exists()
        return
    analyze(tmp_path/'input/video.mp4', ctx)
    assert calls[1:] == [list('2345'), ['3'], list('6789')]
    rows = json.loads(final.read_text(encoding='utf-8'))['performances']
    assert [p['segmentId'] for p in rows] == list('0123456789')
    assert rows[3]['events'][0]['start'] == pytest.approx(6.65)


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


def test_emotion_requests_refill_slots_and_keep_timeline(tmp_path, monkeypatch):
    from threading import Event
    from app.core.config import settings
    from app.services import translation

    monkeypatch.setattr(settings, 'gemini_parallel_requests', 2)
    for folder in ('transcripts','frames','audio/original'):
        (tmp_path/folder).mkdir(parents=True, exist_ok=True)
    sf.write(tmp_path/'audio/original/a.wav', np.zeros(96*16000), 16000)
    segments = [dict(id=str(i), text='Salom', start=31*i, end=31*i+1) for i in range(4)]
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps(dict(segments=segments)))
    (tmp_path/'frames/manifest.json').write_text('{"frames":[]}')
    third, spare = Event(), Event()

    def generate(root, model, payload, **kwargs):
        prompt = payload['contents'][0]['parts'][0]['text']
        sid = json.loads(prompt.split('Dialogue: ')[-1])[0]['id']
        if sid == '0':
            assert third.wait(5)
        if sid == '2':
            third.set()
        if sid == '3':
            assert spare.wait(5)
        data = {'performances':[dict(performance(), segmentId=sid)]}
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(data)}]}}]}

    def early(root, context, items):
        assert [p['segmentId'] for p in items] == ['0', '1', '2']
        spare.set()

    monkeypatch.setattr(translation, 'start_first_draft', early)
    context = SimpleNamespace(results={'extracting_audio':{'output':{'parts':[{'file':'a.wav'}]}}},
                              generate=generate, check_stop=lambda:None, report=lambda n:None)
    result = analyze(tmp_path/'input/video.mp4', context)
    saved = json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert [p['segmentId'] for p in saved['performances']] == ['0', '1', '2', '3']
