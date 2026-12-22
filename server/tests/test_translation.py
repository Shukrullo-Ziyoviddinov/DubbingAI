import pytest
from app.schemas.translation import TranslatedLine,validate_coverage,duration_advisory


def test_missing_and_duplicate_segments_rejected():
    line=TranslatedLine(segmentId='a',text='Salom',adaptationNote='',needsReview=False)
    with pytest.raises(ValueError):validate_coverage([line],[{'id':'a'},{'id':'b'}])
    with pytest.raises(ValueError):validate_coverage([line,line],[{'id':'a'}])
    validate_coverage([line],[{'id':'a'}])


def test_timing_estimate_is_only_advisory():
    estimate=duration_advisory('Juda uzun gap '*10,1)
    assert estimate['timingRisk'] and estimate['requiresAudioTimingCheck']
    with pytest.raises(ValueError):duration_advisory('Salom',0)


def test_two_pass_translation(tmp_path):
    import json
    from types import SimpleNamespace
    from app.services.translation import translate
    for folder in ('transcripts','frames'):
        (tmp_path/folder).mkdir()
    seg=dict(id='a',start=0,end=2,text='Hello Petra')
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps({'language':'en','segments':[seg]}))
    (tmp_path/'transcripts/emotions.json').write_text(json.dumps({'performances':[]}))
    (tmp_path/'frames/manifest.json').write_text(json.dumps({'scenes':[{'start':0,'end':2}]}))
    calls=[]
    def generate(root,model,payload):
        calls.append(payload)
        data=({'lines':[dict(segmentId='a',text='Salom, Petra',adaptationNote='',needsReview=False)],
               'glossary':[dict(source='Petra',target='Petra',kind='name')]} if len(calls)==1 else
              {'lines':[dict(segmentId='a',approved=True,correctedText='Salom, Petra!',issues=[])]})
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(data)}]}}]}
    ctx=SimpleNamespace(doc={'targetLanguage':'uz'},generate=generate,check_stop=lambda:None,report=lambda n:None)
    result=translate(tmp_path/'input/video.mp4',ctx)
    saved=json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert len(calls)==2 and saved['segments'][0]['text']=='Salom, Petra!'
    assert saved['glossary'][0]['target']=='Petra'
    assert saved['audioTimingVerified'] is False
