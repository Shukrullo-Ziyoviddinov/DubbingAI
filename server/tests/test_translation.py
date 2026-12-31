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


@pytest.mark.parametrize('early', ['off', 'ready', 'changed'])
def test_two_pass_translation(tmp_path, early):
    from contextlib import ExitStack
    import json
    from types import SimpleNamespace
    from app.services.translation import translate, start_first_draft
    for folder in ('transcripts','frames'):
        (tmp_path/folder).mkdir()
    seg=dict(id='a',start=0,end=2,text='Hello Petra')
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps({'language':'en','segments':[seg]}))
    items = [dict(segmentId='a', emotion='happy')]
    (tmp_path/'transcripts/emotions.json').write_text(json.dumps({'performances':items}))
    (tmp_path/'frames/manifest.json').write_text(json.dumps({'scenes':[{'start':0,'end':2}]}))
    calls=[]
    def generate(root,model,payload):
        calls.append(payload)
        data=({'lines':[dict(segmentId='a',text='Salom, Petra',adaptationNote='',needsReview=False)],
               'glossary':[dict(source='Petra',target='Petra',kind='name')]} if
               'glossary' in payload['generationConfig']['responseJsonSchema']['properties'] else
              {'lines':[dict(segmentId='a',approved=True,correctedText='Salom, Petra!',issues=[])]})
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(data)}]}}]}
    ctx=SimpleNamespace(doc={'targetLanguage':'uz'},generate=generate,check_stop=lambda:None,report=lambda n:None)
    with ExitStack() as ctx.resources:
        ctx.stages=[SimpleNamespace(name='translating')]
        start_first_draft(tmp_path, ctx, [])
        assert not hasattr(ctx, 'draft_task')
        if early != 'off':
            start_first_draft(tmp_path, ctx, items if early == 'ready' else [dict(segmentId='a', emotion='fear')])
            ctx.draft_task[2].result()
        result=translate(tmp_path/'input/video.mp4',ctx)
    assert result['firstDraftPrefetched'] == (early == 'ready')
    saved=json.loads((tmp_path/result['file']).read_text(encoding='utf-8'))
    assert len(calls)==(3 if early == 'changed' else 2) and saved['segments'][0]['text']=='Salom, Petra!'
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


def test_short_replies_interruptions_and_unclear_speech_keep_their_ids():
    from app.services.speaker_detection import _merge_breath_groups

    def cue(n, text, **kwargs):
        return dict(id=str(n), start=n, end=n + .95, text=text, speakerIds=['same'], **kwargs)

    lines = [
        cue(0, 'Coming?'), cue(1, 'no.'), cue(2, 'Wait—'), cue(3, 'listen!'),
        cue(4, 'When it rains,'), cue(5, 'we stay'), cue(6, 'at home.'),
        cue(7, 'This time,'), cue(8, 'perhaps', uncertain=True), cue(9, 'it will snow.'),
        cue(10, 'You know,'), cue(11, 'well', speakerUncertain=True), cue(12, 'go on.'),
    ]
    result = _merge_breath_groups(lines)
    assert [row['id'] for row in result] == [str(i) for i in range(13) if i not in (5, 6)]
    assert result[4]['text'] == 'When it rains, we stay at home.'
    assert result[4]['sourceSegmentIds'] == ['4', '5', '6']
    assert result[4]['end'] == lines[6]['end'] and lines[4]['text'] == 'When it rains,'
    for ids in (['UNKNOWN'], ['A', 'B'], []):
        assert len(_merge_breath_groups([{**s, 'speakerIds': ids} for s in lines[4:6]])) == 2


def test_binding_terms_are_whole_words_with_uzbek_case_endings():
    from app.services.uzbek_dialogue import dialogue_issues

    terms = [dict(source='Ann', target='Enn'), dict(source='Tom', target='Tom')]
    assert not dialogue_issues("Joanne arrives tomorrow.", "Joan ertaga keladi.", terms, "en")
    assert not dialogue_issues("Ann's book is for Tom.", "Ennning kitobi Tomga.", terms, "en")
    assert dialogue_issues("Call Tom!", "Tomoshani boshla!", terms, "en") == ['glossary_mismatch: Tom']


@pytest.mark.parametrize(('source', 'text', 'expected'), [
    ('$2 million.', 'Ikki million dollar.', []),
    ('$2 million.', 'O‘n ikki million dollar.', ['check_amount']),
    ('I paid $35.', "O'ttiz besh dollarimni berdim.", []),
    ('It costs 100 dollars.', 'Yuz yevro turadi.', ['check_amount']),
    ('It costs $1,250.', 'Ming ikki yuz ellik dollar turadi.', []),
    ('It costs €30.', 'O‘ttiz yevro turadi.', []),
    ('It costs $50.99.', 'Narxi ellik dollar, to‘qson to‘qqiz sent.', []),
    ("They don't know her.", 'Uni tanishadi.', ['check_negation']),
    ("They don't know her.", 'Uni tanimaydi.', []),
    ("She doesn't agree.", 'U rozi emas.', []),
    ("She doesn't agree.", 'U ko‘nmas.', ['check_unfinished_verb']),
    ("Did he arrive?", 'U keldi.', ['check_question']),
])
def test_script_checks(source, text, expected):
    from app.services.uzbek_dialogue import dialogue_issues
    assert dialogue_issues(source, text, [], 'en') == expected


def test_timing_edit_does_not_reverse_negation_or_relationship():
    from app.services.uzbek_dialogue import timing_edit_allowed

    assert not timing_edit_allowed('Men bugun bora olmayman.', 'Bugun boraman.', [])
    assert not timing_edit_allowed('Bugun biz bilan borasizmi?', 'Borasanmi?', [])
    assert not timing_edit_allowed('Senga kerak bo‘ladi.', 'Sizga kerak.', [])
    assert timing_edit_allowed('Bugun biz bilan borasizmi?', 'Biz bilan borasizmi?', [])
    assert not timing_edit_allowed('O‘n dollarimni qaytar.', 'O‘nni qaytar.', [])
    assert not timing_edit_allowed('Men aytmoqchi edim…', 'Men aytdim.', [])


def test_do_not_complete_an_interruption_on_behalf_of_the_speaker():
    from app.schemas.translation import ReviewLine
    from app.services.translation import _final_line

    original = dict(id='a', text='But I was—', start=0, end=2)
    draft = TranslatedLine(segmentId='a', text='Axir men…', adaptationNote='', needsReview=False)
    review = ReviewLine(segmentId='a', correctedText='Axir men kelgandim.', approved=True, issues=[])
    saved = _final_line(original, {'targetSeconds': 2}, draft, review, [], 'en')
    assert saved['text'] == 'Axir men…' and saved['needsReview']
    review.correctedText = 'Ammo men shuni…'
    saved = _final_line(original, {'targetSeconds': 2}, draft, review, [], 'en')
    assert 'interruption_reworded' in saved['issues'] and saved['needsReview']


def test_factual_loss_reverts_to_checked_draft_and_its_own_markup():
    from app.schemas.translation import ReviewLine
    from app.services.translation import _final_line

    original = dict(id='a', text='Sam paid $5.', start=0, end=3)
    terms = [dict(source='Sam', target='Sem')]
    draft = TranslatedLine(segmentId='a', text='Sem besh dollar berdi.', adaptationNote='', needsReview=False,
                           annotatedText='[kinoyali]Sem besh dollar berdi.[/kinoyali]')
    review = ReviewLine(segmentId='a', correctedText='O‘n dollar berdi.', approved=True, issues=[])
    saved = _final_line(original, {'targetSeconds': 3}, draft, review, terms, 'en')
    assert saved['text'] == draft.text and saved['annotatedText'] == draft.annotatedText
    assert saved['needsReview'] and 'review_edit_rejected: check_amount' in saved['issues']
    # Neither wording is safe. Do not invent a third variant.
    draft.text = 'Sem berdi.'
    saved = _final_line(original, {'targetSeconds': 3}, draft, review, terms, 'en')
    assert saved['text'] == review.correctedText and 'check_amount' in saved['issues']


def test_register_is_directional_and_speaker_hints_can_be_uncertain():
    from app.services.translation import _check_address

    history, warnings = {}, []
    a, b = dict(speakerIds=['A']), dict(speakerIds=['B'])
    _check_address(history, a, 'B', 'Sizga nima kerak?', warnings)
    _check_address(history, b, 'A', 'Sen kimsan?', warnings)
    _check_address(history, a, 'C', 'Kelasanmi?', warnings)
    _check_address(history, dict(a, speakerUncertain=True), 'B', 'Senga aytdim.', warnings)
    assert not warnings
    _check_address(history, a, 'B', 'Ovozingni pasaytir.', warnings)
    assert warnings == ['check_address: siz']


def test_scene_batches_pass_reviewed_context_and_flag_unresolved_problems(tmp_path):
    import json
    from types import SimpleNamespace
    from app.services.translation import translate

    def save(name, value):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    segments = [dict(id=str(i), text='Hello.', start=i*2, end=i*2 + 1.8, speakerIds=['a']) for i in range(24)]
    segments[0]['text'] = 'How are you, Kate?'
    segments[10]['text'] = 'Is it open?'
    segments[11]['text'] = 'Depends.'
    segments[12]['text'] = 'Speak softly.'
    segments[13]['uncertain'] = True
    for s in segments[12:]:
        s['start'] += 6
        s['end'] += 6
    save('transcripts/transcript.json', dict(language='en', segments=segments))
    save('transcripts/emotions.json', dict(performances=[dict(segmentId='0', frames=['private.jpg'])]))
    save('frames/manifest.json', dict(scenes=[dict(start=0, end=24), dict(start=30, end=54)]))
    term = dict(source='Kate', target='Keyt', kind='name')
    save('translated/glossary.json', [term])
    prompts = []

    def generate(root, model, payload):
        prompt = payload['contents'][0]['parts'][0]['text']
        assert 'private.jpg' not in prompt
        data = json.loads(prompt.split('\nDATA\n')[1])
        prompts.append(data)
        rows = data.get('context', data)['dialogue']
        lines = []
        review = 'draft' in data
        for row in reversed(rows):
            text = {'0': 'Qalaysiz, Keyt?' if not review else 'Keyt, siz yaxshimisiz?',
                    '10': 'Ochiqmi?', '11': 'Vaziyatga qarab.' if review else 'Qarab turibdi.',
                    '12': 'Ovozingni pasaytir.'}.get(row['id'], 'Salom.')
            if review:
                lines.append(dict(segmentId=row['id'], correctedText=text, approved=True, issues=[]))
            else:
                lines.append(dict(segmentId=row['id'], text=text, addressee='Kate', needsReview=False,
                                  adaptationNote=''))
        reply = dict(lines=lines)
        if not review:
            reply['glossary'] = [dict(term, target='Ket')]
        return {'candidates': [dict(finishReason='STOP', content=dict(parts=[dict(text=json.dumps(reply))]))]}

    ctx = SimpleNamespace(doc={}, generate=generate, check_stop=lambda: None, report=lambda _: None)
    result = translate(tmp_path / 'input/video.mp4', ctx)
    script = json.loads((tmp_path / result['file']).read_text(encoding='utf-8'))
    assert len(prompts) == 4 and len(prompts[0]['dialogue']) == 12
    assert prompts[0]['following'][0]['id'] == '12'
    assert prompts[0]['dialogue'][-1]['idiomHint']
    assert prompts[1]['localChecks']['11'] == ['check_idiom']
    assert prompts[2]['previousTranslation'][-1]['text'] == 'Vaziyatga qarab.'
    assert prompts[2]['addressExamples'][0]['text'] == 'Keyt, siz yaxshimisiz?'
    assert prompts[3]['localChecks'] == {'12': ['check_address: siz'], '13': ['source_uncertain']}
    assert script['glossary'] == [term]
    assert [row['id'] for row in script['segments']] == [s['id'] for s in segments]
    assert not script['segments'][11]['issues']
    assert all(script['segments'][i]['needsReview'] for i in (12, 13))
