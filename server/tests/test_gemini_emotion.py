from types import SimpleNamespace

import pytest

from app.services.gemini_tts import build_tts_payload
from app.services.tts import prepare_take


SEGMENT = dict(id='a', start=10, end=16, text='Sen kelding. Men seni kutgandim.')
MODEL = 'gemini-3.8-flash-tts'


def part(perf, segment=SEGMENT, model=MODEL):
    payload, _ = build_tts_payload(segment, perf, 'Kore', model)
    return payload['contents'][0]['parts'][0]


@pytest.mark.parametrize('emotion, expected', [
    ('anger', 'angry'), ('fear', 'frightened'), ('sadness', 'sorrowful'),
    ('surprise', 'startled'), ('happy', 'happy'), ('sarcasm', 'sarcastic'),
    ('excitement', 'excited'),
])
def test_style_is_separate_from_the_transcript(emotion, expected):
    result = part(dict(emotion=emotion, intensity='high', speed='fast', instruction='Do not read me'))
    assert result['text'] == SEGMENT['text']
    style = result['speechMetadata']['style']
    assert expected in style and 'intense' in style and 'brisk' in style
    assert 'Do not read me' not in str(result)


def test_neutral_and_legacy_inputs():
    assert part(None) == {'text': SEGMENT['text']}
    assert part(dict(emotion='neutral', intensity='medium')) == {'text': SEGMENT['text']}
    for model in ('gemini-3.8-flash-lite-tts', MODEL):
        result = part(dict(emotion='anger', delivery=['whispering', 'shouting']), model=model)
        style = result['speechMetadata']['style']
        assert 'whisper' in style and 'loudly' not in style
    old = part(dict(emotion='fear', intensity='low'), model='gemini-2.5-flash-preview-tts')
    assert 'speechMetadata' not in old and 'restrained' in old['text']


def test_time_events_keep_words_whole_and_suppress_duplicate_cues():
    events = [dict(kind='breath', start=12.1, end=12.4),
              dict(kind='pause', start=12, end=12.25),
              dict(kind='laugh', start=15.7, end=16),
              dict(kind='sob', start=8, end=9)]
    result = part(dict(events=events))
    assert result['text'] == 'Sen kelding. <breath> Men seni kutgandim. <laugh>'
    assert part(dict(events=events, uncertain=True))['text'] == 'Sen kelding. <short pause> Men seni kutgandim.'
    assert '<long pause>' in part(dict(events=[dict(kind='pause', start=12, end=13)]))['text']


def test_annotation_fallback_does_not_override_actor_or_manual_edit():
    marked = dict(SEGMENT, annotatedText='[jahldor]' + SEGMENT['text'] + '[/jahldor]')
    assert 'angry' in part({}, marked)['speechMetadata']['style']
    assert 'happy' in part(dict(emotion='happy'), marked)['speechMetadata']['style']
    assert 'speechMetadata' not in part({}, dict(marked, text='Yangi gap.'))


def test_style_changes_cache_without_changing_dialogue(tmp_path):
    ctx = SimpleNamespace(doc={'ttsProvider': 'gemini'})
    def key(emotion):
        return prepare_take(tmp_path, ctx, SEGMENT, dict(emotion=emotion), 'Kore', MODEL, 'a', {}, stems=[])[0]
    assert key('anger') != key('happy')
    assert key('anger') == key('anger')


def test_recovery_keeps_the_emotion_and_records_selected_direction(tmp_path, monkeypatch):
    from app.core.config import settings
    from test_tts import _pcm_response

    sent = []
    def generate(root, model, body, **kwargs):
        sent.append(body['contents'][0]['parts'][0])
        return _pcm_response(2400 if len(sent) == 1 else 36000)

    monkeypatch.setattr(settings, 'tts_verification', 'off')
    monkeypatch.setattr(settings, 'gemini_tts_max_takes', 2)
    ctx = SimpleNamespace(doc={'ttsProvider': 'gemini'}, generate=generate)
    perf = dict(emotion='fear', delivery=['whispering'], intensity='high', speed='fast')
    _, render = prepare_take(tmp_path, ctx, SEGMENT, perf, 'Kore', MODEL, 'a', {}, stems=[])
    _, chosen = render()
    assert sent[0]['text'] == sent[1]['text'] == chosen['spokenText'] == SEGMENT['text']
    assert 'brisk' in sent[0]['speechMetadata']['style']
    assert 'brisk' not in chosen['speechStyle']
    assert 'frightened' in chosen['speechStyle'] and 'near-whisper' in chosen['speechStyle']
    assert 'stage whisper' in sent[0]['speechMetadata']['style']
    assert chosen['speechStyle'] == sent[1]['speechMetadata']['style']


def test_pitch_energy_rhythm_and_pause_are_measured_locally():
    import numpy as np
    from app.services.gemini_prosody import contour, direct

    def voice(hz, amplitude, rate):
        t = np.arange(32000)/16000
        return amplitude*(1+.65*np.sin(2*np.pi*t*rate))*np.sin(2*np.pi*t*hz)

    clip = np.r_[voice(130, .05, 2), np.zeros(8000), voice(190, .2, 5)]
    shape = contour(clip)
    assert shape['volume'] == 'building in volume'
    assert shape['pitch'] == 'rising pitch'
    assert shape['rhythm'] == 'accelerating'
    assert len(shape['gaps']) == 1
    seg = dict(SEGMENT, end=14.5)
    perf = direct(seg, dict(events=[dict(kind='breath', start=12.17, end=12.41)]), clip)
    assert len(perf['events']) == 1
    assert perf['events'][0]['start'] == pytest.approx(12, abs=.07)
    assert '<breath>' in part(perf, seg)['text']
    assert contour(np.zeros(16000)) == {}
    assert direct(dict(seg, speakerIds=['a', 'b']), {}, clip)['contour'] == {}


def test_two_beat_delivery_and_stress_in_one_request(tmp_path, monkeypatch):
    from app.core.config import settings
    from test_tts import _pcm_response

    monkeypatch.setattr(settings, 'tts_verification', 'off')
    marked = '[hayratda]Sen kelding.[/hayratda] [mehribon]Men faqat seni kutgandim.[/mehribon]'
    line = dict(SEGMENT, annotatedText=marked, text='Sen kelding. Men faqat seni kutgandim.')
    calls = []
    def generate(root, model, body, **kwargs):
        calls.append(body)
        return _pcm_response(72000)
    ctx = SimpleNamespace(doc={'ttsProvider': 'gemini'}, generate=generate)
    previous = dict(text='Maxfiy savol?', end=9.8)
    _, render = prepare_take(tmp_path, ctx, line, dict(intensity='high'), 'Kore', MODEL, 'a', {},
                             stems=[], neighbors=(previous, None))
    _, meta = render()
    assert len(calls) == 1 and 'Maxfiy' not in str(calls)
    item, = calls[0]['contents'][0]['parts']
    assert item['text'] == 'Sen kelding. Men FAQAT seni kutgandim.'
    assert meta['spokenText'] == line['text'] == meta['scriptText']
    assert 'start startled, then turn gentle' in meta['speechStyle']
    assert 'answering' in meta['speechStyle']


def test_context_and_hesitation_do_not_add_words():
    from app.services.gemini_prosody import direct

    seg = dict(SEGMENT, text='Men… men ayta olmayman—')
    perf = direct(seg, dict(events=[dict(kind='pause', start=11, end=11.6)]), None,
                  following=dict(start=16.1, text='Nega?'))
    assert perf['sceneCue'] == 'break off mid-thought'
    assert part(perf, seg)['text'] == seg['text']
    assert 'hesitate' in part(perf, seg)['speechMetadata']['style']
    assert not direct(seg, {}, None, following=dict(start=25, text='Nega?'))['sceneCue']
    name = dict(SEGMENT, text='Emilian Hotorn')
    assert part(dict(events=[dict(kind='pause', start=13, end=13.3)]), name)['text'] == name['text']


def test_emotion_only_failure_never_orders_another_gemini_reading(tmp_path, monkeypatch):
    from app.services import quality_control as qc
    from test_qc import _setup_job_dir
    video = _setup_job_dir(tmp_path)
    def verdicts(root, ctx, batch, *args):
        return {s['id']: SimpleNamespace(pronunciationOk=True, emotionMatch=False,
                                       translationOk=True, issues=[]) for s in batch}
    monkeypatch.setattr(qc, '_ai_qc_batch', verdicts)
    monkeypatch.setattr(qc, '_repair_segment', lambda *a, **kw: pytest.fail('extra generation'))
    ctx = SimpleNamespace(doc={'ttsProvider':'gemini', 'durationSeconds':3}, results={},
                          check_stop=lambda:None, report=lambda _:None)
    result = qc.check_quality(video, ctx)
    assert not result['passed'] and not result['repairedCount']


def test_intense_delivery_keeps_name_clear_and_sob_at_phrase_break():
    seg = dict(SEGMENT, text='Abdug‘affor Qodirov, meni eshityapsizmi?')
    result = part(dict(delivery=['crying', 'shouting'], emotion='sadness',
                       intensity='high', events=[dict(kind='sob', start=12.6, end=13)]), seg)
    assert result['text'] == 'Abdug‘affor Qodirov, <sob> meni eshityapsizmi?'
    style = result['speechMetadata']['style']
    assert 'controlled' in style and 'tearful' in style and 'articulate names' in style


def test_fast_long_dialogue_keeps_word_endings_and_suppresses_extra_pauses():
    text = 'Qishlogʻimga qaytgunimcha, qorovulga qo‘ng‘iroq qilib xabar ber.'
    result = part(dict(speed='fast', contour={'rhythm':'accelerating'},
                       events=[dict(kind='pause', start=10.5, end=11.5),
                               dict(kind='breath', start=12, end=12.2)]),
                  dict(SEGMENT, text=text, end=13))
    style = result['speechMetadata']['style']
    assert 'finish every word' in style and 'accelerating' not in style and 'brisk' not in style
    assert result['text'].replace(' <short pause>', '').replace(' <breath>', '') == text.replace('ʻ','‘')
    assert result['text'].count('<') <= 1


def test_quiet_whisper_lift_has_headroom_and_does_not_amplify_silence():
    import io
    import numpy as np
    import soundfile as sf
    from app.services.gemini_tts import _lift_quiet_whisper

    line = dict(SEGMENT, text='G‘ayrat, sekinroq gapir.')
    result = part(dict(delivery=['whispering', 'breathy']), line)
    assert 'voiced near-whisper' in result['speechMetadata']['style']
    assert result['text'] == line['text']

    for amp in (0., .01, .92):
        wav = io.BytesIO()
        sf.write(wav, amp*np.sin(np.arange(24000)*.07), 24000, format='WAV')
        data, gain = _lift_quiet_whisper(wav.getvalue())
        actual, sr = sf.read(io.BytesIO(data))
        assert len(actual) == 24000 and sr == 24000 and max(abs(actual)) < 1
        if amp == .01:
            assert 0 < gain <= 6.03 and max(abs(actual)) > .015
        else:
            assert data == wav.getvalue() and gain == 0
