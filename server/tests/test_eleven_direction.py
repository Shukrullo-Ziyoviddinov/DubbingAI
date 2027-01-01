import json
import re
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import pytest

from app.services import emotion_analysis as analysis, elevenlabs_tts as el
from app.services.eleven_direction import direct, TAGS, DELIVERY, REACTIONS, breath_candidates, lead_duration


def perform(text='Avval kutdim. Endi juda kech.', **kw):
    segment = dict(start=10, end=14, speakerIds=['a'], text=text)
    perf = dict(targetSeconds=4, **kw)
    p, style = direct(text, segment, perf)
    assert re.sub(r'\[[^\]]+\] ?', '', p).strip() == text
    return p, style


def test_natural_and_ambiguous():
    assert not perform(emotion='neutral',delivery=['normal'])[1]
    assert not perform(uncertain=True,emotion='anger',delivery=['shouting'])[1]
    assert not perform(delivery=['whispering','shouting'])[1]
    assert not perform(events=[dict(kind='laugh',start=9,end=9.5)])[1]
    assert not perform(emotion='unclear',instruction='[laughs]',evidence='[shouts]')[1]
    assert not perform('Nima?!',emotion='neutral',sourceDelivery={'energyRangeDb':30})[1]
    assert perform(delivery=['whispering'],emotion='anger')[1]==['whispers']
    assert perform(emotion='happy')[1]==['happy']
    assert perform(emotion='excitement')[1]==['excited']
    assert perform('Hozir!',emotion='anger',delivery=['shouting'],intensity='low')[1]==['restrained anger']


def test_timed_reactions_and_changes():
    events = [dict(kind='breath',start=10,end=10.3),
              dict(kind='pause',start=11.4,end=11.9)]
    assert perform(emotion='hopeful', endTone='sadness', events=events)[0] == (
        '[inhales] [hopeful] Avval kutdim. [sad] Endi juda kech.')
    laugh = dict(kind='laugh',start=11.5,end=11.9)
    assert perform(delivery=['laughing'],events=[laugh,laugh])[0] == (
        'Avval kutdim. [laughs] Endi juda kech.')
    assert perform(events=[dict(kind='sigh',start=13.6,end=14)])[0].endswith(' [sighs]')
    assert not perform('Hotorin',events=[laugh])[1]
    assert not perform(events=[events[1]])[1]
    assert perform(emotion='sadness', intensity='variable',
                   sourceDelivery=dict(pitchChangeSt=-5,energyRangeDb=14))[1]==['sad','softly']


def test_crowded_line_and_speaker_guard():
    p=dict(targetSeconds=.8,emotion='sadness',delivery=['crying'],
           events=[dict(kind='breath',start=0,end=.2)])
    assert direct('Buni aytma!',dict(start=0,end=.8),p)[1]==['tearful']
    assert direct('Buni aytma!',dict(start=0,end=.8,speakerIds=['a','b']),p)[1]==[]


def test_catalog_preserves_words():
    for emotion in TAGS:
        assert perform(emotion=emotion)[1]
    for mode in DELIVERY:
        assert perform(delivery=[mode])[1]
    for event in REACTIONS:
        assert perform(events=[dict(kind=event,start=10,end=10.4)])[1]


def test_unvoiced_window_is_only_a_candidate():
    t = dict(id='x', start=1.2, end=2)
    audio = np.zeros(32000)
    args = ([t], {'x':0}, [t], 0)
    assert not breath_candidates(audio,*args)
    audio[9600:16000] = np.random.default_rng(4).normal(size=6400)*np.linspace(.01,.005,6400)
    assert breath_candidates(audio,*args)[0][:3] == ('x',.6,1.0)
    perf = dict(targetSeconds=.8,events=[dict(leadIn=True,kind='breath',start=.6,end=1)])
    prompt, style = direct('Salom.',t,perf)
    assert prompt=='[inhales] Salom.'
    assert lead_duration(t,perf,style)==.6
    assert lead_duration(t,perf,[])==0
    assert not breath_candidates(audio,[dict(end=1.1),t],{'x':1},[t],0)
    audio[11200:12000] *= 8
    assert not breath_candidates(audio,*args)


def test_eleven_analysis_to_payload(tmp_path):
    for sub in ['transcripts','audio/original','frames']:
        (tmp_path/sub).mkdir(parents=True)
    sf.write(tmp_path/'audio/original/a.wav',np.zeros(80000),16000)
    segment=dict(id='one',start=1,end=4,text='Buni sira istamaydi.')
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps(dict(segments=[segment])))
    (tmp_path/'frames/manifest.json').write_text('{"frames":[]}')
    calls=[]
    def generate(root, model, payload, **kw):
        calls.append(payload)
        assert 'endTone' in json.dumps(payload['generationConfig'])
        row=dict(segmentId='one',emotion='worried',endTone='worried',leadSound='none',delivery=['soft'],
                 speed='normal',intensity='low',events=[dict(kind='sigh',start=.66,end=.97)],
                 instruction='Ohista',uncertain=False,evidence='Audible exhale')
        body=json.dumps(dict(performances=[row]))
        return dict(candidates=[dict(finishReason='STOP',content=dict(parts=[dict(text=body)]))])
    ctx=SimpleNamespace(doc={'ttsProvider':'elevenlabs'},generate=generate,report=lambda n:None,
        check_stop=lambda:None,results={'extracting_audio':{'output':{'parts':[{'file':'a.wav'}]}}})
    analysis.analyze(tmp_path/'input/video.mp4',ctx)
    item=json.loads((tmp_path/'transcripts/emotions.json').read_text(encoding='utf8'))['performances'][0]
    assert len(calls)==1 and item['events'][0]['leadIn']
    req=SimpleNamespace(segment=segment,voice='a',model=el.MODEL,verification=('off',),
                        performance=dict(item,targetSeconds=3))
    prompt,config,_=el.prepare(req)
    assert prompt=='[sighs] [softly, worried] Buni sira istamaydi.'
    assert config['payload']['model_id']=='eleven_v4_turbo'
    with pytest.raises(ValueError):
        analysis.Performance.model_validate(item)
