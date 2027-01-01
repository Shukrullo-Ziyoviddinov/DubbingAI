import base64
import json
from types import SimpleNamespace

import mongomock
import numpy as np
import pytest
import soundfile as sf

import main
from app.services.synchronization import align_speech, time_stretch
from test_api import client


def _write_tone(path, seconds: float, freq: float = 220.0, sr: int = 24000):
    t = np.linspace(0, seconds, int(round(seconds * sr)), endpoint=False)
    audio = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, audio, sr, subtype='PCM_16')


def test_stream_overlaps_only_text_request_and_keeps_timing_edit(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from threading import Event, get_ident
    from app.services import synchronization as sync, tts, navoiy_tts

    path = tmp_path/'input/video.mp4'
    (tmp_path/'translated').mkdir()
    script = tmp_path/'translated/dialogue_uz.json'
    segments = [dict(id=f's{i}', start=i*2., end=i*2.+1., text='Salom.') for i in range(5)]
    segments[0]['text'] = 'Bu juda ham uzun tarjima qilingan matn.'
    script.write_text(json.dumps(dict(segments=segments)))
    monkeypatch.setattr(sync.settings, 'gemini_translation_model', 'test')
    monkeypatch.setattr(sync.settings, 'tts_verification', 'off')
    monkeypatch.setattr(navoiy_tts, 'extract_speaker_references', lambda root: {})
    monkeypatch.setattr(sync, 'timing_edit_allowed', lambda *args: True)
    started, release = Event(), Event()
    owner = get_ident()
    calls = []

    def generate(root, model, payload):
        assert get_ident() != owner
        calls.append(model)
        started.set()
        assert release.wait(5)
        data = dict(segmentId='s0', shortText='Qisqa gap.', note='')
        return {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(data)}]}}]}

    def render(sid):
        assert get_ident() == owner
        if sid == 's2':
            assert started.wait(5)
            release.set()
        seconds = 3. if sid == 's0' else .8
        f = tmp_path/(sid+'.wav')
        _write_tone(f, seconds)
        return f.read_bytes(), dict(durationSeconds=seconds)

    monkeypatch.setattr(tts, '_navoiy_line', lambda root, ctx, seg, *args:
                        ('A', 'voice', seg['id'], lambda: render(seg['id'])))
    monkeypatch.setattr(sync, 'prepare_take', lambda *args: ('edited', lambda: render('edit')))
    with ExitStack() as stack:
        ctx = SimpleNamespace(doc={'ttsProvider':'navoiy'}, resources=stack, generate=generate,
            stages=[SimpleNamespace(name=n) for n in ('synthesizing_tts', 'synchronizing_audio')],
            report=lambda n: None, check_stop=lambda: None)
        tts.synthesize(path, ctx)
        result = align_speech(path, ctx)
        assert result['earlyTimingRequests'] == result['condensedCount'] == 1
        assert calls == ['test']
        assert json.loads(script.read_text())['segments'][0]['text'] == 'Qisqa gap.'
        assert json.loads((tmp_path/'tts/manifest.json').read_text())['segments'][0]['cacheKey'] == 'edited'
        track = tmp_path/result['audioFile']
        expected = track.read_bytes()
        assert align_speech(path, ctx)['reusedAudioCount'] == 5
        assert track.read_bytes() == expected
        # A retry has a new pipeline object. The saved WAV and audit must
        # still be reusable without changing the assembled speech at all.
        del ctx.alignment_cache
        assert align_speech(path, ctx)['reusedAudioCount'] == 5
        assert track.read_bytes() == expected
        _write_tone(tmp_path/'tts/s4.wav', .8, 320.)
        assert align_speech(path, ctx)['reusedAudioCount'] == 4
        assert track.read_bytes() != expected
        _write_tone(tmp_path/'sync/segments/s2.wav', .8, 450.)
        assert align_speech(path, ctx)['reusedAudioCount'] == 4
        # A longer replacement shifts the next speaker's available window.
        _write_tone(tmp_path/'tts/s3.wav', 2.8)
        assert align_speech(path, ctx)['reusedAudioCount'] == 3
        rows = json.loads((tmp_path/'sync/manifest.json').read_text())['segments']
        assert rows[4]['alignedStart'] >= rows[3]['alignedEnd']


def _pcm_response(seconds: float = 0.8, sr: int = 24000) -> dict:
    frames = int(round(seconds * sr))
    # Audible synthetic tone with a quiet tail, not a silent DC offset.
    tone = 4000 * np.sin(np.arange(frames) * .06)
    tone[-480:] = 0
    raw = tone.astype('<i2').tobytes()
    return {
        'candidates': [
            {
                'finishReason': 'STOP',
                'content': {
                    'parts': [
                        {
                            'inlineData': {
                                'mimeType': f'audio/L16;rate={sr}',
                                'data': base64.b64encode(raw).decode(),
                            }
                        }
                    ]
                },
            }
        ]
    }


def test_time_stretch_preserves_sample_rate_and_adjusts_duration(tmp_path):
    src = tmp_path / 'in.wav'
    dst = tmp_path / 'out.wav'
    _write_tone(src, 2.5)
    time_stretch(src, dst, 1.25)
    info = sf.info(dst)
    assert info.samplerate == 24000
    assert info.channels == 1
    assert 1.85 <= info.duration <= 2.15


@pytest.mark.parametrize('errors, seconds, keep', [(0, 1, True), (1, 1, False), (0, 1.2, False)])
def test_alternate_tempo_must_improve_pronunciation_and_preserve_time(
        tmp_path, monkeypatch, errors, seconds, keep):
    from app.services import speech_verification, synchronization
    dest = tmp_path / 'voice.wav'
    _write_tone(dest, 1)
    before = dest.read_bytes()
    initial = dict(letterIssues=[dict(unit="g'", heard='g')], missingWords=[], unitErrors=1)
    better = dict(aligned=True, recognized="oyog'i", letterIssues=[], missingWords=[], unitErrors=errors)

    def render(src, dst, tempo, *, atempo_only):
        assert atempo_only and tempo == 1.06
        _write_tone(dst, seconds, 340)

    monkeypatch.setattr(synchronization, 'time_stretch', render)
    monkeypatch.setattr(speech_verification, 'check_sync_audio', lambda *_: better)
    result, _ = synchronization._try_alternate_tempo(tmp_path/'src.wav', dest, 1.06, {}, initial, 1., 1.)
    assert bool(result.get('alternateTempo')) == keep
    assert (before != dest.read_bytes()) == keep
    assert not dest.with_suffix('.alternate.wav').exists()


def test_pause_extension_uses_existing_silence_only(tmp_path):
    from app.services.synchronization import _restore_pauses

    path = tmp_path / 'line.wav'
    seg = dict(start=4, end=6)
    events = [dict(kind='pause', start=4.75, end=5.25)]
    _write_tone(path, 2)
    assert _restore_pauses(path, seg, events, 2.5) == 0
    samples, sr = sf.read(path)
    samples[22800:25200] = 0
    sf.write(path, samples, sr)
    assert _restore_pauses(path, seg, events, 2) == 0
    assert _restore_pauses(path, seg, events, 2.25) == .25
    result, _ = sf.read(path)
    assert len(result) == int(2.25 * sr)
    np.testing.assert_array_equal(result[:22800], samples[:22800])
    np.testing.assert_array_equal(result[-22800:], samples[-22800:])


def test_align_speech_handles_overlaps_and_tempo(tmp_path):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    (tmp_path / 'translated').mkdir()
    (tmp_path / 'transcripts').mkdir()
    (tmp_path / 'tts').mkdir()

    _write_tone(tmp_path / 'tts/seg_01.wav', 1.2)
    _write_tone(tmp_path / 'tts/seg_02.wav', 2.4)
    _write_tone(tmp_path / 'tts/seg_03.wav', 1.0)

    (tmp_path / 'translated/dialogue_uz.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'id': 'seg_01', 'start': 1.0, 'end': 2.5, 'text': 'Birinchi gap', 'speakerIds': ['SPEAKER_01']},
                    {'id': 'seg_02', 'start': 2.0, 'end': 4.0, 'text': 'Ikkinchi gap', 'speakerIds': ['SPEAKER_01']},
                    {'id': 'seg_03', 'start': 2.1, 'end': 3.5, 'text': 'Uchinchi gap', 'speakerIds': ['SPEAKER_02']},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'transcripts/emotions.json').write_text(
        json.dumps(
            {
                'performances': [
                    {'segmentId': 'seg_01', 'events': [{'kind': 'pause', 'start': 1.4, 'end': 1.6}]}
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'tts/manifest.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'segmentId': 'seg_01', 'speakerId': 'SPEAKER_01', 'status': 'done', 'file': 'tts/seg_01.wav'},
                    {'segmentId': 'seg_02', 'speakerId': 'SPEAKER_01', 'status': 'done', 'file': 'tts/seg_02.wav'},
                    {'segmentId': 'seg_03', 'speakerId': 'SPEAKER_02', 'status': 'done', 'file': 'tts/seg_03.wav'},
                ]
            }
        ),
        encoding='utf-8',
    )

    ctx = SimpleNamespace(
        doc={'durationSeconds': 6.0},
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=lambda *a, **kw: None,
    )
    out = align_speech(video, ctx)
    assert out['segmentCount'] == 3
    assert out['stretchedCount'] == 1
    assert out['overlapCount'] >= 1
    manifest = json.loads((tmp_path / 'sync/manifest.json').read_text(encoding='utf-8'))
    by_id = {s['segmentId']: s for s in manifest['segments']}
    # Same speaker seg_02 shifted after seg_01 ends
    assert by_id['seg_02']['alignedStart'] > by_id['seg_01']['alignedEnd']
    # Different speaker seg_03 preserves original start
    assert by_id['seg_03']['alignedStart'] == 2.1
    assert by_id['seg_01']['preservedPauses'] == 1
    assert (tmp_path / 'sync/dubbed_speech.wav').is_file()


def test_align_speech_refines_onset_from_dialogue_stem(tmp_path):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    (tmp_path / 'translated').mkdir()
    (tmp_path / 'tts').mkdir()
    (tmp_path / 'stems').mkdir()

    # Dialogue stem is silent until 1.25s, then active from 1.25s to 2.30s
    sr = 44100
    stem = np.zeros((int(3.0 * sr), 2), dtype=np.float32)
    t = np.linspace(0, 1.05, int(1.05 * sr), endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    s0 = int(1.25 * sr)
    stem[s0:s0 + len(tone), 0] = tone
    stem[s0:s0 + len(tone), 1] = tone
    sf.write(tmp_path / 'stems/part_000000_dialogue.wav', stem, sr, subtype='FLOAT')

    _write_tone(tmp_path / 'tts/seg_01.wav', 0.9)
    (tmp_path / 'translated/dialogue_uz.json').write_text(
        json.dumps({'segments': [{'id': 'seg_01', 'start': 1.0, 'end': 2.5, 'text': 'Salom', 'speakerIds': ['SPEAKER_01']}]}),
        encoding='utf-8',
    )
    (tmp_path / 'tts/manifest.json').write_text(
        json.dumps({'segments': [{'segmentId': 'seg_01', 'speakerId': 'SPEAKER_01', 'status': 'done', 'file': 'tts/seg_01.wav'}]}),
        encoding='utf-8',
    )
    ctx = SimpleNamespace(
        doc={'durationSeconds': 3.0},
        results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'part_000000_dialogue.wav'}]}}},
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=lambda *a, **kw: None,
    )
    align_speech(video, ctx)
    manifest = json.loads((tmp_path / 'sync/manifest.json').read_text(encoding='utf-8'))
    seg = manifest['segments'][0]
    assert seg['acousticOnsetRefined'] is True
    assert 1.20 <= seg['alignedStart'] <= 1.30


def test_align_speech_condenses_and_resynthesizes_overlong_segment(tmp_path, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, 'tts_verification', 'off')

    monkeypatch.setattr(settings, 'gemini_translation_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'gemini_tts_model', 'gemini-2.5-flash-preview-tts')

    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    (tmp_path / 'translated').mkdir()
    (tmp_path / 'tts').mkdir()
    _write_tone(tmp_path / 'tts/seg_01.wav', 2.0)

    (tmp_path / 'translated/dialogue_uz.json').write_text(
        json.dumps(
            {
                'segments': [
                    {
                        'id': 'seg_01',
                        'start': 0.0,
                        'end': 1.0,
                        'originalText': 'Short line.',
                        'text': 'Bu juda ham uzun tarjima qilingan matn bo‘lib qoldi.',
                        'speakerIds': ['SPEAKER_01'],
                    }
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'tts/manifest.json').write_text(
        json.dumps(
            {
                'segments': [
                    {
                        'segmentId': 'seg_01',
                        'speakerId': 'SPEAKER_01',
                        'voice': 'Kore',
                        'model': 'gemini-2.5-flash-preview-tts',
                        'status': 'done',
                        'file': 'tts/seg_01.wav',
                    }
                ]
            }
        ),
        encoding='utf-8',
    )

    calls = []

    def fake_generate(root, model, payload):
        calls.append(model)
        if 'responseJsonSchema' in payload.get('generationConfig', {}):
            return {
                'candidates': [
                    {
                        'finishReason': 'STOP',
                        'content': {
                            'parts': [
                                {
                                    'text': json.dumps(
                                        {'segmentId': 'seg_01', 'shortText': 'Qisqa gap.', 'note': 'condensed'}
                                    )
                                }
                            ]
                        },
                    }
                ]
            }
        return _pcm_response(0.8)

    ctx = SimpleNamespace(
        doc={'durationSeconds': 2.0},
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=fake_generate,
    )
    from app.services import synchronization as sync_service
    original_stretch = sync_service.time_stretch

    def assert_checkpoint(*args, **kwargs):
        saved = json.loads((tmp_path / 'translated/dialogue_uz.json').read_text(encoding='utf-8'))
        assert saved['segments'][0]['text'] == 'Qisqa gap.'
        assert saved['segments'][0]['timingEdited']
        return original_stretch(*args, **kwargs)

    monkeypatch.setattr(sync_service, 'time_stretch', assert_checkpoint)
    out = align_speech(video, ctx)
    assert out['condensedCount'] == 1
    assert calls == ['gemini-3.5-flash-lite', 'gemini-2.5-flash-preview-tts']
    updated = json.loads((tmp_path / 'translated/dialogue_uz.json').read_text(encoding='utf-8'))
    assert updated['segments'][0]['text'] == 'Qisqa gap.'
    assert updated['segments'][0]['annotatedText'] == 'Qisqa gap.'
    assert updated['segments'][0]['beforeTimingEdit'].startswith('Bu juda')
    # Simulate reassembly after QC. Do not repeatedly shorten this same turn.
    _write_tone(tmp_path / 'tts/seg_01.wav', 3.0)
    out = align_speech(video, ctx)
    assert out['condensedCount'] == 0 and len(calls) == 2
    sync = json.loads((tmp_path / 'sync/manifest.json').read_text(encoding='utf-8'))
    assert sync['segments'][0]['tempo'] <= 1.10
    assert sync['segments'][0]['needsReview']


def test_sync_uses_real_gap_instead_of_dropping_verb_ending(tmp_path):
    for folder in ('translated', 'tts', 'frames'):
        (tmp_path/folder).mkdir()
    segments = [
        dict(id='one', start=1.4, end=2.22, text='Ayollar uni yoqtirmaydi.'),
        dict(id='two', start=3.16, end=5.0, text='Nega?'),
    ]
    (tmp_path/'translated/dialogue_uz.json').write_text(json.dumps(dict(segments=segments)))
    (tmp_path/'frames/manifest.json').write_text(json.dumps(dict(scenes=[dict(start=0,end=3.33)])))
    items = []
    for sid, duration in [('one', 1.55), ('two', .6)]:
        _write_tone(tmp_path/f'tts/{sid}.wav', duration)
        items.append(dict(segmentId=sid, speakerId='a', status='done', file=f'tts/{sid}.wav'))
    (tmp_path/'tts/manifest.json').write_text(json.dumps(dict(segments=items)))
    ctx = SimpleNamespace(doc=dict(durationSeconds=6), report=lambda n:None, check_stop=lambda:None)
    out = align_speech(tmp_path/'input/video.mp4', ctx)
    assert out['condensedCount'] == out['stretchedCount'] == out['reviewCount'] == 0
    synced = json.loads((tmp_path/out['file']).read_text(encoding='utf-8'))['segments']
    assert synced[0]['alignedEnd'] < synced[1]['alignedStart']


def test_turbo_respects_cut_and_uses_gap_before_speeding_whisper(tmp_path):
    for folder in ('translated', 'tts', 'frames'):
        (tmp_path/folder).mkdir()
    segments = [
        dict(id='one',start=1.5,end=2.5,text='Sekinroq gapir.'),
        dict(id='two',start=2.7,end=4,text='Xo‘p.'),
    ]
    (tmp_path/'translated/dialogue_uz.json').write_text(json.dumps(dict(segments=segments)))
    (tmp_path/'frames/manifest.json').write_text(json.dumps(dict(scenes=[dict(start=1.3,end=3.1)])))
    items = []
    for sid, duration in [('one',1.55), ('two',.6)]:
        _write_tone(tmp_path/f'tts/{sid}.wav',duration)
        items.append(dict(segmentId=sid,speakerId='a',status='done',speechStyle=['whispers'],
                          file=f'tts/{sid}.wav'))
    (tmp_path/'tts/manifest.json').write_text(json.dumps(dict(segments=items)))
    ctx = SimpleNamespace(doc=dict(durationSeconds=6,ttsProvider='elevenlabs'),
                          report=lambda n:None,check_stop=lambda:None)
    out = align_speech(tmp_path/'input/video.mp4',ctx)
    first, second = json.loads((tmp_path/out['file']).read_text(encoding='utf-8'))['segments']
    assert first['alignedStart'] == 1.3 and first['tempo'] == 1.055
    assert first['alignedEnd'] < second['alignedStart']


def test_sync_endpoints(client):
    main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={}).json()['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'sync').mkdir(exist_ok=True)
        (root / 'sync/manifest.json').write_text('{"segments": []}', encoding='utf-8')
        _write_tone(root / 'sync/dubbed_speech.wav', 0.5)
        assert client.get(f'/api/jobs/{uid}/sync').status_code == 200
        assert client.get(f'/api/jobs/{uid}/sync/audio').status_code == 200
    finally:
        main.app.state.store.remove(uid)
