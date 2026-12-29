import asyncio
import base64
import json
import re
import subprocess

import mongomock
import numpy as np

import main
from app.core.config import settings
from app.services import gemini_client, separation_service
from app.workers import dubbing_worker as worker
from test_api import client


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


def test_api_access_token_and_rate_limit(client, monkeypatch):
    main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    main._RATE_BUCKETS.clear()
    monkeypatch.setattr(settings, 'api_access_token', type(settings.api_access_token)('secret-123'))
    monkeypatch.setattr(settings, 'rate_limit_per_minute', 10)

    # Health is always open
    assert client.get('/api/health').status_code == 200
    # Protected endpoints require token
    assert client.post('/api/jobs', json={}).status_code == 401
    assert client.post('/api/jobs', json={}, headers={'X-API-Key': 'wrong'}).status_code == 401
    res = client.post('/api/jobs', json={}, headers={'Authorization': 'Bearer secret-123'})
    assert res.status_code == 201
    uid = res.json()['jobId']
    try:
        for _ in range(9):
            assert client.get(f'/api/jobs/{uid}', headers={'X-API-Key': 'secret-123'}).status_code == 200
        assert client.get(f'/api/jobs/{uid}', headers={'X-API-Key': 'secret-123'}).status_code == 429
    finally:
        main._RATE_BUCKETS.clear()
        main.app.state.store.remove(uid)


def test_serve_built_client_index(client):
    res = client.get('/')
    assert res.status_code == 200


def test_full_17_stage_e2e_pipeline(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, 'tts_verification', 'off')
    main._RATE_BUCKETS.clear()
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    store = main.app.state.store
    monkeypatch.setattr(settings, 'storage_provider', 'local')
    monkeypatch.setattr(settings, 'gemini_free_project_confirmed', True)
    monkeypatch.setattr(settings, 'gemini_transcription_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'transcript_audit', 'off')  # synthetic audio, no local weights required
    monkeypatch.setattr(settings, 'gemini_analysis_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'gemini_translation_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'gemini_qc_model', 'gemini-3.5-flash-lite')
    monkeypatch.setattr(settings, 'gemini_tts_model', 'gemini-2.5-flash-preview-tts')

    class DummySeparator:
        sample_rate = 44100

        def separate_numpy(self, data, sample_rate=44100):
            n = len(data)
            bg = np.full((n, 2), 0.02, dtype=np.float32)
            voc = np.full((n, 2), 0.10, dtype=np.float32)
            return {'Vocals': voc, 'Instrumental': bg}

    monkeypatch.setattr(separation_service, 'load_separator', lambda: DummySeparator())
    monkeypatch.setattr(separation_service, 'device_info', lambda: {'device': 'cpu'})

    def fake_generate(self, model, payload, estimated_usage=None, audio_seconds=0, check=lambda: None):
        if 'tts' in model:
            return _pcm_response(0.9)
        schema_props = payload.get('generationConfig', {}).get('responseJsonSchema', {}).get('properties', {})
        if 'segments' in schema_props and 'language' in schema_props:
            data = {
                'language': 'en',
                'segments': [{'start': 0.2, 'end': 1.4, 'text': 'Hello world.', 'language': 'en', 'uncertain': False}],
            }
        elif 'voices' in schema_props and 'turns' in schema_props:
            data = {
                'voices': [{'label': 'SPEAKER_01', 'description': 'warm voice'}],
                'turns': [{'start': 0.2, 'end': 1.4, 'label': 'SPEAKER_01', 'uncertain': False}],
            }
        elif 'performances' in schema_props:
            raw_text = ''.join(p.get('text', '') for p in payload['contents'][0]['parts'] if 'text' in p)
            m = re.search(r'seg_\d+', raw_text)
            sid = m.group(0) if m else 'seg_0'
            data = {
                'performances': [
                    {
                        'segmentId': sid,
                        'emotion': 'happy',
                        'delivery': ['normal'],
                        'speed': 'normal',
                        'intensity': 'medium',
                        'events': [],
                        'instruction': 'Tabiiy va iliq ohangda ayting.',
                        'uncertain': False,
                        'evidence': 'clear tone',
                    }
                ]
            }
        elif 'glossary' in schema_props:
            raw_text = ''.join(p.get('text', '') for p in payload['contents'][0]['parts'] if 'text' in p)
            m = re.search(r'seg_\d+', raw_text)
            sid = m.group(0) if m else 'seg_0'
            data = {
                'lines': [{'segmentId': sid, 'text': 'Salom dunyo.', 'adaptationNote': 'natural', 'needsReview': False}],
                'glossary': [],
            }
        elif 'lines' in schema_props:
            raw_text = ''.join(p.get('text', '') for p in payload['contents'][0]['parts'] if 'text' in p)
            m = re.search(r'seg_\d+', raw_text)
            sid = m.group(0) if m else 'seg_0'
            data = {
                'lines': [{'segmentId': sid, 'approved': True, 'correctedText': 'Salom dunyo.', 'issues': []}]
            }
        else:
            raw_text = ''.join(p.get('text', '') for p in payload['contents'][0]['parts'] if 'text' in p)
            m = re.search(r'seg_\d+', raw_text)
            sid = m.group(0) if m else 'seg_0'
            data = {
                'segments': [{'segmentId': sid, 'translationOk': True, 'pronunciationOk': True, 'emotionMatch': True, 'issues': []}]
            }
        return {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(data)}]}}]}

    monkeypatch.setattr(gemini_client.GeminiClient, 'generate', fake_generate)

    uid = client.post('/api/jobs', json={}).json()['jobId']
    video_src = tmp_path / 'e2e.mp4'
    subprocess.run(
        [
            settings.ffmpeg_path, '-y', '-v', 'error',
            '-f', 'lavfi', '-i', 'color=size=160x120:duration=2.0',
            '-f', 'lavfi', '-i', 'sine=frequency=300:duration=2.0',
            '-c:v', 'mpeg4', '-c:a', 'aac', str(video_src),
        ],
        check=True,
    )

    try:
        with video_src.open('rb') as f:
            up = client.post(f'/api/jobs/{uid}/upload', files={'video': ('e2e.mp4', f)})
        assert up.status_code == 200
        assert client.post(f'/api/jobs/{uid}/start').status_code == 200

        doc = worker.claim(db)
        worker.process(db, store, doc, asyncio.Event())

        job = client.get(f'/api/jobs/{uid}').json()
        assert job['status'] == 'ready'
        assert job['currentStage'] == 'export_ready'
        assert job['export']['verified'] is True
        assert job['qc']['passed'] is True

        for fmt in ('mp4', 'mp3'):
            assert client.get(f'/api/jobs/{uid}/download?format={fmt}').status_code == 200

        assert client.post(f'/api/jobs/{uid}/download/confirm').status_code == 200
        assert client.get(f'/api/jobs/{uid}/download?format=mp4').status_code == 410
    finally:
        store.remove(uid)
