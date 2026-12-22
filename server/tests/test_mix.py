import json
from types import SimpleNamespace

import mongomock
import numpy as np
import soundfile as sf

import main
from app.services.audio_mixer import mix_audio
from test_api import client


def _write_stereo(path, seconds: float, freq: float = 110.0, amp: float = 0.08, sr: int = 44100):
    t = np.linspace(0, seconds, int(round(seconds * sr)), endpoint=False)
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    sf.write(path, stereo, sr, subtype='FLOAT')


def _write_mono(path, seconds: float, freq: float = 260.0, amp: float = 0.35, sr: int = 24000):
    t = np.linspace(0, seconds, int(round(seconds * sr)), endpoint=False)
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, mono, sr, subtype='PCM_16')


def test_mix_audio_balances_normalizes_and_prevents_clipping(tmp_path):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    (tmp_path / 'stems').mkdir()
    (tmp_path / 'sync').mkdir()
    (tmp_path / 'transcripts').mkdir()

    _write_stereo(tmp_path / 'stems/part_000000_background.wav', 1.0, amp=0.06)
    _write_stereo(tmp_path / 'stems/part_000001_background.wav', 1.0, amp=0.06)
    _write_mono(tmp_path / 'sync/dubbed_speech.wav', 2.0, amp=0.35)
    (tmp_path / 'sync/manifest.json').write_text('{"segments": []}', encoding='utf-8')
    (tmp_path / 'transcripts/emotions.json').write_text(
        json.dumps({'performances': [{'segmentId': 'seg_01', 'intensity': 'high', 'delivery': ['shouting']}]}),
        encoding='utf-8',
    )

    ctx = SimpleNamespace(
        doc={},
        results={
            'separating_dialogue': {
                'output': {
                    'parts': [
                        {'dialogue': 'd0.wav', 'background': 'part_000000_background.wav'},
                        {'dialogue': 'd1.wav', 'background': 'part_000001_background.wav'},
                    ]
                }
            }
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
    )

    out = mix_audio(video, ctx)
    assert out['sampleRate'] == 44100
    assert out['channels'] == 2
    assert out['clippingDetected'] is False
    assert out['peakDbfs'] <= 0.0
    assert out['balanceStatus'] == 'ok'
    assert (tmp_path / 'mix/dubbed_audio.wav').is_file()
    assert (tmp_path / 'mix/manifest.json').is_file()
    assert not (tmp_path / 'mix/background_full.wav').exists()


def test_mix_audio_suppresses_speech_band_leakage_during_dialogue(tmp_path):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'v')
    (tmp_path / 'stems').mkdir()
    (tmp_path / 'sync').mkdir()
    (tmp_path / 'transcripts').mkdir()

    _write_stereo(tmp_path / 'stems/part_000000_background.wav', 2.0, freq=1000.0, amp=0.12)
    _write_mono(tmp_path / 'sync/dubbed_speech.wav', 2.0, amp=0.30)
    (tmp_path / 'sync/manifest.json').write_text('{"segments": []}', encoding='utf-8')
    (tmp_path / 'transcripts/transcript.json').write_text(
        json.dumps({'segments': [{'id': 'seg_01', 'start': 0.3, 'end': 1.5, 'text': 'Hello'}]}),
        encoding='utf-8',
    )
    ctx = SimpleNamespace(
        doc={},
        results={'separating_dialogue': {'output': {'parts': [{'dialogue': 'd0.wav', 'background': 'part_000000_background.wav'}]}}},
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
    )
    mix_audio(video, ctx)
    manifest = json.loads((tmp_path / 'mix/manifest.json').read_text(encoding='utf-8'))
    assert manifest['leakageSuppressionApplied'] is True
    assert manifest['suppressedIntervals'] == 1


def test_mix_endpoints(client):
    main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={}).json()['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'mix').mkdir(exist_ok=True)
        (root / 'mix/manifest.json').write_text('{"file": "mix/dubbed_audio.wav"}', encoding='utf-8')
        _write_stereo(root / 'mix/dubbed_audio.wav', 0.5)
        assert client.get(f'/api/jobs/{uid}/mix').status_code == 200
        assert client.get(f'/api/jobs/{uid}/mix/audio').status_code == 200
    finally:
        main.app.state.store.remove(uid)
