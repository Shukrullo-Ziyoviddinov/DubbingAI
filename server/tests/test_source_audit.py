import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.services import source_audit as audit, transcription


def line(start, end, text):
    return dict(start=start, end=end, text=text, language='en', uncertain=False)


def phrase(start, end, text, score=.99):
    words = text.split()
    step = (end - start) / len(words)
    return dict(language='en', words=[
        dict(text=' ' + w, confidence=score, start=round(start + i * step, 3),
             end=round(start + (i + 1) * step, 3)) for i, w in enumerate(words)])


def agreed(item):
    return {**item, 'confidence': .96}


def test_retime_then_recover_real_missing_line():
    primary = [line(2, 4.5, 'Let me go.'), line(5, 6, 'Please hurry!')]
    speech = [phrase(1, 2.7, 'Let me go.'), phrase(3, 4, 'Please hurry!'),
              phrase(5, 6, 'It is late.')]
    regions = [dict(start=1, end=2.7), dict(start=3, end=4), dict(start=5, end=6)]
    result, events = audit.reconcile(primary, speech, regions, agreed)
    assert [(i['start'], i['text']) for i in result] == [
        (1, 'Let me go.'), (3, 'Please hurry!'), (5, 'It is late.')]
    assert result[-1]['uncertain']
    assert [e['kind'] for e in events] == ['retimed', 'retimed', 'recovered']
    assert primary[1]['start'] == 5


def test_short_response_merged_by_whisper_is_not_lost_or_duplicated():
    joined = phrase(0, .6, 'No.')
    joined['words'] += phrase(.84, 1.84, 'I have to leave.')['words']
    speech = [dict(start=0, end=.6), dict(start=1, end=1.9)]
    result, _ = audit.reconcile([line(0, 1.02, 'No.')], [joined], speech, agreed)
    assert [r['text'] for r in result] == ['No.', 'I have to leave.']
    assert result[0]['end'] <= result[1]['start']
    assert audit.reconcile(result, [joined], speech, agreed)[0] == result


def test_probe_when_both_long_contexts_miss_reply():
    speech = [dict(start=2, end=2.42)]
    probed = dict(line(2, 2.42, 'Why?'), confidence=.94)
    found, _ = audit.reconcile([], [], speech, agreed, lambda _: probed)
    assert [s['text'] for s in found] == ['Why?']
    found, events = audit.reconcile([], [], speech, agreed, lambda _: None)
    assert not found and events[0]['kind'] == 'uncovered_voice'


@pytest.mark.parametrize('other', [None, dict(text='Run.', confidence=.98, language='en'),
                                   dict(text='Go.', confidence=.33, language='en')])
def test_no_automatic_insertion_when_uncertain(other):
    speech = [dict(start=2, end=2.5)]
    found, events = audit.reconcile([], [phrase(2, 2.5, 'Go.')], speech, lambda _: other)
    assert not found and 'review_gap' in {e['kind'] for e in events}
    assert not audit.reconcile([], [phrase(2, 2.5, 'Go.')], [], agreed)[0]


def test_do_not_replace_existing_conflicting_speech():
    found, events = audit.reconcile([line(1, 2, 'Wait here.')], [phrase(1, 2, 'Please hurry!')],
                                    [dict(start=1, end=2)], agreed)
    assert found[0]['text'] == 'Wait here.' and found[0]['uncertain']
    assert events[0]['kind'] == 'text_conflict'


def test_repeated_replies_at_different_times_are_distinct():
    src = [line(.4, 1, 'No.'), line(1.2, 1.7, 'No.')]
    result, events = audit.reconcile(src, [phrase(.4, 1, 'No.'), phrase(1.2, 1.7, 'No.')],
                                    [dict(start=.4, end=1.7)], agreed)
    assert result == src and not events


def test_windows_are_ordered_for_long_overlapping_activity():
    spans = [dict(start=0, end=82)] + [dict(start=i, end=i+4) for i in range(1, 79)]
    windows = list(audit._groups(spans, 82))
    assert windows[0][0] == 0 and windows[-1][1] == 82
    assert all(0 < end-start <= 25 for start, end in windows)
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:]))


def test_continuous_speech_keeps_the_first_and_last_replies():
    regions = [dict(start=0, end=60)]
    windows = list(audit._groups(regions, 60))
    heard = [[phrase(1, 2, 'Come here.')], [phrase(23, 24, 'Hold on.')],
             [phrase(57, 59, 'We should leave.')]]
    groups = audit._review_groups(windows, heard, [line(23, 24, 'Hold on.')], regions)
    assert [(spans[0]['start'], spans[0]['end']) for _, _, spans in groups] == windows
    result = [s for group in groups for s in audit.reconcile(*group, agreed)[0]]
    assert [s['text'] for s in result] == ['Come here.', 'Hold on.', 'We should leave.']


def test_decoder_boundary_never_duplicates_a_partial_sentence():
    regions = [dict(start=0, end=40)]
    primary = [line(21, 23, 'We are going home.')]
    windows = list(audit._groups(regions + primary, 40))
    heard = [[phrase(21, 22, 'We are')], [phrase(22, 23, 'going home.')]]
    groups = audit._review_groups(windows, heard, primary, regions)
    assert len(groups) == 1
    result, events = audit.reconcile(*groups[0], agreed)
    assert result == primary and not events


def test_name_requires_established_spelling_and_independent_confirmation():
    phrases = [phrase(0, 2, 'Marta Nelson went home.'),
               phrase(4, 7, 'It was Marta Nelson, after all.')]
    lines = [line(0, 2, 'Marta Nelson went home.'), line(4, 6, 'It was my tea Nelson,')]
    events = []
    audit._check_names(lines, phrases, lambda _: None, events)
    assert lines[-1]['text'] == 'It was my tea Nelson,' and events[-1]['kind'] == 'name_conflict'
    audit._check_names(lines, phrases, agreed, events)
    assert lines[-1]['text'] == 'It was Marta Nelson,' and lines[-1]['uncertain']
    assert events[-1]['kind'] == 'restored_name'
    lines[1]['text'] = 'It was Martin Nelson,'
    audit._check_names(lines, phrases, agreed, events)
    assert lines[1]['text'] == 'It was Martin Nelson,'


@pytest.mark.parametrize('reference, error, correct', [
    ('I met Amina.', 'Please call a mina!', 'Please call Amina!'),
    ('Ali Bek came home.', 'A li Bek, stay.', 'Ali Bek, stay.'),
    ('Meet Ana Li.', 'I saw an a Li.', 'I saw Ana Li.'),
    ('We saw José García.', 'Ask jo sé García, please.', 'Ask José García, please.'),
    ('We called Jean-Luc Martin.', 'Find Jean-Luc mar tin!', 'Find Jean-Luc Martin!'),
    ('I know Siobhán O’Neil.', 'I called o neil.', 'I called O’Neil.'),
    ('O‘tkir Karimov keldi.', 'Men o‘ t kir Karimov dedim.', 'Men O‘tkir Karimov dedim.'),
    ('Это Алина Петрова.', 'Где а лина Петрова?', 'Где Алина Петрова?'),
    ('I know Ana María López.', 'I saw Ana ma ría López.', 'I saw Ana María López.'),
    ('Ali Bek came home.', 'I saw a li.', 'I saw Ali.'),
])
def test_name_recovery_across_scripts_and_positions(reference, error, correct):
    # Evidence may occur later in the film. Do not hard-code the cast or order.
    lines = [line(0, 3, error), line(10, 12, reference)]
    heard = [phrase(0, 3, correct), phrase(10, 12, reference)]
    events = []
    audit._check_names(lines, heard, agreed, events)
    assert lines[0]['text'] == correct and lines[0]['uncertain']
    assert lines[1]['text'] == reference
    assert len(events) == 1 and events[0]['referenceStart'] == 10
    assert events[0]['before']['text'] == error


def test_standalone_name_hint_requires_actual_speech_and_is_local_to_movie():
    heard = [phrase(0, 2, 'Minji arrived.'), phrase(3, 5, 'Find Minji.')]
    def verify(hints):
        lines = [line(0, 2, 'Minji arrived.'), line(3, 5, 'Find min ji.')]
        names = audit._check_names(lines, heard, agreed, [], hints)
        return lines[-1]['text'], [n['name'] for n in names]
    text, names = verify(['Minji', 'Made Up'])
    assert text == 'Find Minji.' and 'Made Up' not in names
    assert verify([])[0] == 'Find min ji.'
    heard[0] = phrase(0, 2, 'Somebody arrived.')
    assert verify(['Minji'])[0] == 'Find min ji.'


@pytest.mark.parametrize('original, heard', [
    ('I saw Martin Nelson.', 'I saw Marta Nelson.'),
    ('I saw 20 Nelson.', 'I saw Marta Nelson.'),
    ('I saw my friend Nelson.', 'I saw Marta Nelson.'),
    ('I saw my, tea Nelson.', 'I saw Marta Nelson.'),
    ('I saw dear Marta Nelson.', 'I saw Marta Nelson.'),
    ('I saw a million dollars.', 'I saw a million dollars.'),
    ('I saw my tea Nelson today.', 'I saw Marta Nelson yesterday.'),
])
def test_protect_distinct_names_numbers_punctuation_and_context(original, heard):
    lines = [line(0, 2, 'Marta Nelson arrived.'), line(3, 5, original)]
    readings = [phrase(0, 2, lines[0]['text']), phrase(3, 5, heard)]
    events = []
    audit._check_names(lines, readings, agreed, events)
    assert lines[1]['text'] == original
    assert not any(e['kind'] == 'restored_name' for e in events)


def test_two_similar_names_with_same_local_spelling_are_review_only():
    source = [line(0, 2, 'Here is Marina Bell.'), line(3, 5, 'Ask Maria Bell.'),
              line(6, 8, 'Call ma ria Bell.')]
    readings = [phrase(0, 2, 'Here is Maria Bell.'), phrase(3, 5, 'Ask Maria Bell.'),
                phrase(6, 8, 'Call Maria Bell.')]
    events = []
    audit._check_names(source, readings, agreed, events)
    assert source[-1]['text'] == 'Call ma ria Bell.' and source[-1]['uncertain']
    assert events[-1]['reason'] == 'ambiguous_spelling'
    assert set(events[-1]['candidates']) == {'Marina Bell', 'Maria Bell'}


def test_same_name_elsewhere_in_confirmation_or_low_score_is_not_enough():
    source = [line(0, 2, 'Here is Marta Nelson.'), line(3, 5, 'Tell mar ta Nelson now.')]
    readings = [phrase(0, 2, source[0]['text']), phrase(3, 5, 'Tell Marta Nelson now.')]
    for answer in (phrase(3, 5, 'Tell Marta Nelson now.', .2), phrase(3, 5, 'Ask Marta Nelson later.')):
        def check(_):
            return audit._phrase(answer['words'], 'en')
        events = []
        audit._check_names(source, readings, check, events)
        assert source[-1]['text'] == 'Tell mar ta Nelson now.'
        assert events[-1]['reason'] == 'unconfirmed'


def test_local_mode_without_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.settings, 'transcript_whisper_path', tmp_path / 'missing.pt')
    monkeypatch.setattr(audit.settings, 'transcript_audit', 'auto')
    src = [line(1, 2, 'Hello')]
    assert audit.audit_source(tmp_path, None, [], src, 2)[1]['status'] == 'unavailable'
    monkeypatch.setattr(audit.settings, 'transcript_audit', 'required')
    with pytest.raises(RuntimeError, match='Whisper'):
        audit.audit_source(tmp_path, None, [], src, 2)


def test_local_integration_uses_original_only_for_confirmation(tmp_path, monkeypatch):
    (tmp_path / 'stems').mkdir()
    (tmp_path / 'audio/original').mkdir(parents=True)
    sf.write(tmp_path / 'stems/voice.wav', np.full(64000, .1), 16000)
    sf.write(tmp_path / 'audio/original/a.wav', np.full(64000, .2), 16000)
    class Fake:
        def __init__(self, path):
            pass

        def regions(self, data, start):
            return [dict(start=.2, end=1), dict(start=2, end=3)]

        def listen(self, data, start, language):
            if data.mean() > .15:
                return [phrase(2, 3, 'What now?')]
            return [phrase(.2, 1, 'Come in.'), phrase(2, 3, 'What now?')]

    monkeypatch.setattr(audit, 'LocalListener', Fake)
    monkeypatch.setattr(audit, 'find_spec', lambda name: True)
    monkeypatch.setattr(audit.settings, 'transcript_audit', 'required')
    monkeypatch.setattr(audit.settings, 'transcript_whisper_path', tmp_path / 'stems/voice.wav')
    calls = []

    def generate(*args, **kw):
        calls.append(kw['audio_seconds'])
        body = {'language': 'en', 'segments': [line(.2, 1, 'Come in.')]}
        return {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(body)}]}}]}

    ctx = SimpleNamespace(results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'voice.wav'}]}},
                                   'extracting_audio': {'output': {'parts': [{'file': 'a.wav'}]}}},
                          doc={}, generate=generate, check_stop=lambda: None, report=lambda n: None)
    result = transcription.transcribe(tmp_path / 'input/video.mp4', ctx)
    assert result['quality']['auditCounts'] == {'recovered': 1}
    transcript = json.loads((tmp_path / result['file']).read_text(encoding='utf8'))
    assert [s['id'] for s in transcript['segments']] == ['seg_000001', 'seg_000002']
    assert transcript['segments'][-1]['text'] == 'What now?'
    assert calls == [4]
    evidence = json.loads((tmp_path / result['quality']['auditFile']).read_text(encoding='utf8'))
    assert len(evidence['primarySegments']) == 1
    assert evidence['confirmationSource'] == 'original'


def test_clip_names_are_checked_across_chunks_without_extra_api_calls(tmp_path, monkeypatch):
    (tmp_path / 'stems').mkdir()
    (tmp_path / 'audio/original').mkdir(parents=True)
    sf.write(tmp_path / 'stems/voice.wav', np.full(128000, .1), 16000)
    sf.write(tmp_path / 'audio/original/a.wav', np.full(128000, .2), 16000)
    monkeypatch.setattr(transcription, 'WINDOW', 4)
    monkeypatch.setattr(transcription, 'CONTEXT', 0)
    monkeypatch.setattr(audit.settings, 'transcript_audit', 'required')
    monkeypatch.setattr(audit.settings, 'transcript_whisper_path', tmp_path / 'stems/voice.wav')
    monkeypatch.setattr(audit, 'find_spec', lambda _: True)
    calls, checks = [], []

    class Listener:
        def __init__(self, path):
            pass

        def regions(self, data, start):
            return [dict(start=1, end=2), dict(start=5, end=6)]

        def listen(self, data, start, language):
            if data.mean() > .15:
                checks.append(start)
            if start < 3:
                return [phrase(1, 2, 'Bekzod arrived.')]
            return [phrase(5, 6, 'Please find Bekzod!')]

    monkeypatch.setattr(audit, 'LocalListener', Listener)

    def generate(root, model, payload, **kw):
        assert 'personNames' in payload['generationConfig']['responseJsonSchema']['properties']
        calls.append(kw['audio_seconds'])
        body = {'language': 'en', 'segments': [line(1, 2, 'Please find bek zod!')]}
        if len(calls) == 1:
            body.update(segments=[line(1, 2, 'Bekzod arrived.')], personNames=['Bekzod', 'Phantom'])
        return {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(body)}]}}]}

    ctx = SimpleNamespace(results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'voice.wav'}]}},
                                   'extracting_audio': {'output': {'parts': [{'file': 'a.wav'}]}}},
                          doc={}, generate=generate, check_stop=lambda: None, report=lambda n: None)
    result = transcription.transcribe(tmp_path / 'input/video.mp4', ctx)
    assert calls == [4, 4] and len(checks) == 1 and checks[0] > 4
    data = json.loads((tmp_path / result['file']).read_text(encoding='utf8'))
    assert data['segments'][1]['text'] == 'Please find Bekzod!'
    report = json.loads((tmp_path / result['quality']['auditFile']).read_text(encoding='utf8'))
    assert report['primarySegments'][1]['text'] == 'Please find bek zod!'
    assert [n['name'] for n in report['nameCandidates']] == ['Bekzod']
    assert report['events'][-1]['referenceStart'] == 1

