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


def test_spoken_predicate_and_markup_stay_in_sync():
    from app.services.uzbek_dialogue import annotated_dialogue, edit_dialogue

    text = edit_dialogue('Ayollar uni yoqtirmas .', "Women don't like him.")
    assert text == 'Ayollar uni yoqtirmaydi.'
    assert annotated_dialogue(text, '[jahldor]Ayollar uni yoqtirmas.[/jahldor]') == text
    assert edit_dialogue('Balki, u yoqtirmas.') == 'Balki, u yoqtirmas.'
    assert edit_dialogue('U yoqtirmas?') == 'U yoqtirmas?'
    assert edit_dialogue('U bunday emas.') == 'U bunday emas.'
    assert edit_dialogue('Nimadeb o‘ylaysiz ?') == 'Nima deb o‘ylaysiz?'
    assert edit_dialogue('Bu uyda bo‘yoq yo‘q.') == 'Bu uyda bo‘yoq yo‘q.'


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
    for call in calls:
        prompt = call['contents'][0]['parts'][0]['text']
        assert 'yoqtirmaydi' in prompt and 'suggestedSyllables' in prompt
        assert 'maxTargetChars' not in prompt
    assert saved['glossary'][0]['target']=='Petra'
    assert saved['audioTimingVerified'] is False


def test_timing_edit_preserves_money_names_questions_and_tone():
    from app.services.uzbek_dialogue import timing_annotation, timing_edit_allowed

    text = 'Emilian, yuz ming dollar ham kammi?'
    glossary = [{'target': 'Emilian'}]
    for rejected in ['Emilian, ming dollar kammi?', 'Yuz ming dollar kammi?',
                     'Emilian, yuz ming dollar kam.', 'Emilian, yuz ming kammi?']:
        assert not timing_edit_allowed(text, rejected, glossary)
    short = 'Emilian, yuz ming dollar kammi?'
    assert timing_edit_allowed(text, short, glossary)
    seg = dict(text=text, annotatedText=f'[hayratda]{text}[/hayratda]')
    assert timing_annotation(seg, short) == f'[hayratda]{short}[/hayratda]'
    seg['text'] = 'Yangi gap.'
    assert timing_annotation(seg, short) == short
    assert timing_edit_allowed('Bu mutlaqo to‘g‘ri emas.', 'Bu to‘g‘ri emas.', [])
