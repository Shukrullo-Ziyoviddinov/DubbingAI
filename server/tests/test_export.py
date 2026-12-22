import json
import subprocess
from types import SimpleNamespace

import mongomock
import numpy as np
import soundfile as sf

import main
from app.core.config import settings
from app.services.video_export import export_video
from test_api import client


def _make_sample_video(path, seconds: float = 1.5):
    subprocess.run(
        [
            settings.ffmpeg_path,
            '-y',
            '-v',
            'error',
            '-f',
            'lavfi',
            '-i',
            f'color=size=160x120:duration={seconds}',
            '-f',
            'lavfi',
            '-i',
            f'sine=frequency=220:duration={seconds}',
            '-c:v',
            'mpeg4',
            '-c:a',
            'aac',
            str(path),
        ],
        check=True,
    )


def _make_dubbed_wav(path, seconds: float = 1.5, sr: int = 44100):
    t = np.linspace(0, seconds, int(round(seconds * sr)), endpoint=False)
    mono = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(path, np.stack([mono, mono], axis=1), sr, subtype='PCM_16')


def test_export_video_mp4_mkv_wav_mp3_and_preserve_original(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'storage_provider', 'local')
    (tmp_path / 'input').mkdir()
    (tmp_path / 'mix').mkdir()
    video = tmp_path / 'input/video.mp4'
    _make_sample_video(video)
    _make_dubbed_wav(tmp_path / 'mix/dubbed_audio.wav')

    ctx = SimpleNamespace(
        doc={
            'keepOriginalAudio': True,
            'selectedTrack': 1,
            'video': {'tracks': [{'index': 1, 'language': 'eng', 'default': True}]},
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
    )

    out = export_video(video, ctx)
    assert out['verified'] is True
    assert out['videoReencoded'] is False
    assert out['originalAudioPreserved'] is True
    for ext in ('mp4', 'mkv', 'wav', 'mp3'):
        assert (tmp_path / f'output/dubbed.{ext}').is_file()

    manifest = json.loads((tmp_path / 'output/manifest.json').read_text(encoding='utf-8'))
    assert manifest['formats']['mp4']['audioStreams'] == 2
    assert manifest['formats']['mkv']['audioStreams'] == 2
    assert manifest['formats']['wav']['audioStreams'] == 1
    assert manifest['formats']['mp3']['audioStreams'] == 1


def test_export_video_without_original_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'storage_provider', 'local')
    (tmp_path / 'input').mkdir()
    (tmp_path / 'mix').mkdir()
    video = tmp_path / 'input/video.mp4'
    _make_sample_video(video)
    _make_dubbed_wav(tmp_path / 'mix/dubbed_audio.wav')

    ctx = SimpleNamespace(
        doc={
            'keepOriginalAudio': False,
            'selectedTrack': 1,
            'video': {'tracks': [{'index': 1, 'language': 'eng', 'default': True}]},
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
    )

    out = export_video(video, ctx)
    assert out['originalAudioPreserved'] is False
    manifest = json.loads((tmp_path / 'output/manifest.json').read_text(encoding='utf-8'))
    assert manifest['formats']['mp4']['audioStreams'] == 1
    assert manifest['formats']['mkv']['audioStreams'] == 1


def test_download_and_export_endpoints(client):
    main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={}).json()['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'output').mkdir(exist_ok=True)
        (root / 'output/manifest.json').write_text('{"verified": true}', encoding='utf-8')
        for ext in ('mp4', 'mkv', 'wav', 'mp3'):
            (root / f'output/dubbed.{ext}').write_bytes(b'data')

        assert client.get(f'/api/jobs/{uid}/export').status_code == 200
        for ext in ('mp4', 'mkv', 'wav', 'mp3'):
            assert client.get(f'/api/jobs/{uid}/download?format={ext}').status_code == 200
        assert client.get(f'/api/jobs/{uid}/download?format=avi').status_code == 422
    finally:
        main.app.state.store.remove(uid)
