import base64
import json
from types import SimpleNamespace

import mongomock
import numpy as np
import soundfile as sf

import main
from app.services.quality_control import check_quality
from test_api import client


def _write_wav(path, seconds: float, amp: float = 0.05, sr: int = 24000, channels: int = 1):
    t = np.linspace(0, seconds, int(round(seconds * sr)), endpoint=False)
    mono = (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    data = np.stack([mono, mono], axis=1) if channels == 2 else mono
    sf.write(path, data, sr, subtype='PCM_16')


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
                    'parts': [{'inlineData': {'mimeType': f'audio/L16;rate={sr}', 'data': base64.b64encode(raw).decode()}}]
                },
            }
        ]
    }


def _setup_job_dir(tmp_path, bg_amp: float = 0.02):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    for d in ('transcripts', 'translated', 'tts', 'sync/segments', 'mix', 'stems'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    _write_wav(tmp_path / 'stems/part_000000_background.wav', 3.0, amp=bg_amp, sr=44100, channels=2)
    _write_wav(tmp_path / 'stems/part_000000_dialogue.wav', 3.0, amp=0.10, sr=44100, channels=2)
    _write_wav(tmp_path / 'tts/seg_01.wav', 1.0, amp=0.25)
    _write_wav(tmp_path / 'tts/seg_02.wav', 1.0, amp=0.25)
    _write_wav(tmp_path / 'sync/segments/seg_01.wav', 1.0, amp=0.25)
    _write_wav(tmp_path / 'sync/segments/seg_02.wav', 1.0, amp=0.25)
    _write_wav(tmp_path / 'sync/dubbed_speech.wav', 3.0, amp=0.25)
    _write_wav(tmp_path / 'mix/dubbed_audio.wav', 3.0, amp=0.25, sr=44100, channels=2)

    (tmp_path / 'transcripts/transcript.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'id': 'seg_01', 'start': 0.0, 'end': 1.2, 'text': 'Hello.'},
                    {'id': 'seg_02', 'start': 1.5, 'end': 2.8, 'text': 'Goodbye.'},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'transcripts/emotions.json').write_text(
        json.dumps(
            {
                'performances': [
                    {'segmentId': 'seg_01', 'emotion': 'neutral', 'delivery': ['normal'], 'instruction': 'Oddiy.'},
                    {'segmentId': 'seg_02', 'emotion': 'sadness', 'delivery': ['crying'], 'instruction': 'G‘amgin.'},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'translated/dialogue_uz.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'id': 'seg_01', 'start': 0.0, 'end': 1.2, 'originalText': 'Hello.', 'text': 'Salom.', 'needsReview': False, 'issues': []},
                    {'id': 'seg_02', 'start': 1.5, 'end': 2.8, 'originalText': 'Goodbye.', 'text': 'Xayr.', 'needsReview': False, 'issues': []},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'tts/manifest.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'segmentId': 'seg_01', 'speakerId': 'SPEAKER_01', 'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts', 'status': 'done', 'file': 'tts/seg_01.wav'},
                    {'segmentId': 'seg_02', 'speakerId': 'SPEAKER_02', 'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts', 'status': 'done', 'file': 'tts/seg_02.wav'},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'sync/manifest.json').write_text(
        json.dumps(
            {
                'segments': [
                    {'segmentId': 'seg_01', 'tempo': 1.0, 'needsReview': False, 'file': 'sync/segments/seg_01.wav'},
                    {'segmentId': 'seg_02', 'tempo': 1.0, 'needsReview': False, 'file': 'sync/segments/seg_02.wav'},
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'mix/manifest.json').write_text(
        json.dumps({'clippingDetected': False, 'balanceStatus': 'ok'}),
        encoding='utf-8',
    )
    return video


def test_qc_passes_and_repairs_only_problematic_segment(tmp_path, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, 'tts_verification', 'off')

    monkeypatch.setattr(settings, 'gemini_qc_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'gemini_tts_model', 'gemini-2.5-flash-preview-tts')
    video = _setup_job_dir(tmp_path)

    tts_repairs = []

    def fake_generate(root, model, payload, **kwargs):
        if 'responseJsonSchema' in payload.get('generationConfig', {}):
            return {
                'candidates': [
                    {
                        'finishReason': 'STOP',
                        'content': {
                            'parts': [
                                {
                                    'text': json.dumps(
                                        {
                                            'segments': [dict(segmentId='seg_02', translationOk=True, pronunciationOk=True,
                                                              emotionMatch=True, issues=[])] if tts_repairs else [
                                                {'segmentId': 'seg_01', 'translationOk': True, 'pronunciationOk': True, 'emotionMatch': True, 'issues': []},
                                                {'segmentId': 'seg_02', 'translationOk': True, 'pronunciationOk': False, 'emotionMatch': False, 'issues': ['flat_emotion']},
                                            ]
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ]
            }
        voice = payload['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName']
        tts_repairs.append(voice)
        return _pcm_response(0.9)

    ctx = SimpleNamespace(
        doc={
            'durationSeconds': 3.0,
            'voiceAssignments': {
                'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts'},
                'SPEAKER_02': {'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts'},
            },
        },
        results={
            'separating_dialogue': {
                'output': {'parts': [{'dialogue': 'part_000000_dialogue.wav', 'background': 'part_000000_background.wav'}]}
            }
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=fake_generate,
    )

    out = check_quality(video, ctx)
    assert out['passed'] is True
    assert out['repairedCount'] == 1
    assert out['passedCount'] == 1
    assert tts_repairs == ['Puck']
    assert (tmp_path / 'qc/report.json').is_file()


def test_qc_detects_leakage_and_missing_dialogue(tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, 'gemini_qc_model', '')
    video = _setup_job_dir(tmp_path, bg_amp=0.35)
    # Remove seg_02 from translation to simulate missing dialogue
    trans = json.loads((tmp_path / 'translated/dialogue_uz.json').read_text(encoding='utf-8'))
    trans['segments'] = [trans['segments'][0]]
    (tmp_path / 'translated/dialogue_uz.json').write_text(json.dumps(trans), encoding='utf-8')

    ctx = SimpleNamespace(
        doc={
            'durationSeconds': 3.0,
            'voiceAssignments': {
                'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts'},
                'SPEAKER_02': {'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts'},
            },
        },
        results={
            'separating_dialogue': {
                'output': {'parts': [{'dialogue': 'part_000000_dialogue.wav', 'background': 'part_000000_background.wav'}]}
            }
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=lambda *a, **kw: None,
    )

    out = check_quality(video, ctx)
    assert out['passed'] is False
    assert out['leakageWarnings'] == 2
    report = json.loads((tmp_path / 'qc/report.json').read_text(encoding='utf-8'))
    assert report['checks']['missingDialogues'] >= 1
    assert report['checks']['originalLeakageWarnings'] == 2


def test_qc_endpoint(client):
    main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={}).json()['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'qc').mkdir(exist_ok=True)
        (root / 'qc/report.json').write_text('{"passed": true}', encoding='utf-8')
        assert client.get(f'/api/jobs/{uid}/qc').status_code == 200
    finally:
        main.app.state.store.remove(uid)


def test_unresolved_local_mismatch_survives_manual_edits_and_qc(tmp_path, monkeypatch):
    from app.core.config import settings
    from app.services.pronunciation import compare_text
    monkeypatch.setattr(settings, 'gemini_qc_model', '')
    video = _setup_job_dir(tmp_path)
    path = tmp_path / 'tts/manifest.json'
    manifest = json.loads(path.read_text(encoding='utf8'))
    speech = dict(compare_text('Salom', 'salo'), weakLetters=[dict(word='salom', letter='m')])
    manifest['segments'][0].update(model='navoiy-tts', verification=dict(mode='local', needsReview=True,
        spans=[dict(selectedSeed=2, candidates=[dict(seed=2, speech=speech)])]))
    path.write_text(json.dumps(manifest))
    path = tmp_path / 'translated/dialogue_uz.json'
    script = json.loads(path.read_text(encoding='utf8'))
    script['segments'][0]['manualEdited'] = True
    path.write_text(json.dumps(script))
    ctx = SimpleNamespace(doc={'ttsProvider': 'navoiy'}, results={}, check_stop=lambda: None,
                          report=lambda n: None)
    result = check_quality(video, ctx)
    assert not result['passed'] and result['repairedCount'] == 0
    report = json.loads((tmp_path / 'qc/report.json').read_text(encoding='utf8'))
    assert report['checks']['locallyChecked'] == 1
    assert report['checks']['pronunciationIssues'] == 1
    assert report['segments'][0]['speech']['recognized'] == 'salo'
    assert report['segments'][0]['status'] == 'needs_review'


def test_qc_preserves_voice_override(tmp_path):
    video = _setup_job_dir(tmp_path, bg_amp=0.01)
    trans = json.loads((tmp_path / 'translated/dialogue_uz.json').read_text(encoding='utf-8'))
    trans['segments'][0]['voiceOverride'] = 'Charon'
    trans['segments'][0]['manualEdited'] = True
    (tmp_path / 'translated/dialogue_uz.json').write_text(json.dumps(trans), encoding='utf-8')

    tts_m = json.loads((tmp_path / 'tts/manifest.json').read_text(encoding='utf-8'))
    tts_m['segments'][0]['voice'] = 'Charon'
    (tmp_path / 'tts/manifest.json').write_text(json.dumps(tts_m), encoding='utf-8')

    sync_m = {
        'segments': [
            {'segmentId': 'seg_01', 'tempo': 1.0, 'needsReview': False, 'file': 'sync/segments/seg_01.wav'},
            {'segmentId': 'seg_02', 'tempo': 1.0, 'needsReview': False, 'file': 'sync/segments/seg_02.wav'},
        ]
    }
    (tmp_path / 'sync/manifest.json').write_text(json.dumps(sync_m), encoding='utf-8')
    (tmp_path / 'mix/manifest.json').write_text(json.dumps({'clippingDetected': False, 'balanceStatus': 'ok'}), encoding='utf-8')

    def fake_gen(*_a, **_k):
        return {
            'candidates': [{
                'finishReason': 'STOP',
                'content': {'parts': [{'text': json.dumps({'segments': [
                    {'segmentId': 'seg_01', 'translationOk': True, 'pronunciationOk': False, 'emotionMatch': False, 'issues': []},
                    {'segmentId': 'seg_02', 'translationOk': True, 'pronunciationOk': True, 'emotionMatch': True, 'issues': []},
                ]})}]},
            }]
        }

    ctx = SimpleNamespace(
        doc={
            'durationSeconds': 3.0,
            'voiceAssignments': {
                'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts', 'gender': 'female'},
                'SPEAKER_02': {'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts', 'gender': 'male'},
            },
        },
        results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'part_000000_dialogue.wav', 'background': 'part_000000_background.wav'}]}}},
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=fake_gen,
    )
    out = check_quality(video, ctx)
    assert out['repairedCount'] == 0
    rep = json.loads((tmp_path / 'qc/report.json').read_text(encoding='utf-8'))
    seg1_rep = next(s for s in rep['segments'] if s['segmentId'] == 'seg_01')
    assert 'stale_voice_assignment' not in seg1_rep['issues']
    assert seg1_rep['repaired'] is False
