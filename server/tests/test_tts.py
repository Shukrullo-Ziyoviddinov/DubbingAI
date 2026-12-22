import base64
import json
from types import SimpleNamespace

import mongomock
import pytest

import main
from app.services.gemini_client import AIError
from app.services.tts import build_tts_payload, build_tts_prompt, decode_tts_audio, synthesize
from test_api import client


def _pcm_response(frames: int = 2400) -> dict:
    raw = b'\x01\x00' * frames
    return {
        'candidates': [
            {
                'finishReason': 'STOP',
                'content': {
                    'parts': [
                        {
                            'inlineData': {
                                'mimeType': 'audio/L16;rate=24000',
                                'data': base64.b64encode(raw).decode(),
                            }
                        }
                    ]
                },
            }
        ]
    }


def _setup_workspace(tmp_path):
    (tmp_path / 'input').mkdir()
    video = tmp_path / 'input/video.mp4'
    video.write_bytes(b'video')
    (tmp_path / 'translated').mkdir()
    (tmp_path / 'transcripts').mkdir()
    (tmp_path / 'translated/dialogue_uz.json').write_text(
        json.dumps(
            {
                'segments': [
                    {
                        'id': 'seg_01',
                        'start': 0.0,
                        'end': 2.0,
                        'text': 'Salom, ahvolingiz yaxshimi?',
                        'speakerIds': ['SPEAKER_01'],
                    },
                    {
                        'id': 'seg_02',
                        'start': 2.5,
                        'end': 5.0,
                        'text': 'Rahmat, hammasi joyida!',
                        'speakerIds': ['SPEAKER_02'],
                    },
                ]
            }
        ),
        encoding='utf-8',
    )
    (tmp_path / 'transcripts/emotions.json').write_text(
        json.dumps(
            {
                'performances': [
                    {
                        'segmentId': 'seg_01',
                        'emotion': 'sadness',
                        'delivery': ['whispering', 'crying'],
                        'speed': 'slow',
                        'intensity': 'low',
                        'events': [{'kind': 'pause', 'start': 0.8, 'end': 1.2}],
                        'instruction': 'Past ovozda, biroz titroq bilan ayting.',
                    },
                    {
                        'segmentId': 'seg_02',
                        'emotion': 'excitement',
                        'delivery': ['laughing', 'shouting'],
                        'speed': 'fast',
                        'intensity': 'high',
                        'events': [{'kind': 'laugh', 'start': 2.6, 'end': 2.9}],
                        'instruction': 'Baland va quvnoq ohangda ayting.',
                    },
                ]
            }
        ),
        encoding='utf-8',
    )
    return video


def test_build_tts_prompt_includes_emotion_delivery_speed_and_pauses():
    seg = {'id': 'seg_01', 'start': 1.0, 'end': 4.0, 'text': 'Bu juda muhim gap.'}
    perf = {
        'emotion': 'fear',
        'delivery': ['whispering', 'breathy', 'staccato'],
        'speed': 'slow',
        'intensity': 'high',
        'events': [
            {'kind': 'pause', 'start': 2.0, 'end': 2.4},
            {'kind': 'sob', 'start': 3.5, 'end': 3.9},
        ],
        'instruction': 'Qo‘rquv bilan shivirlab ayting.',
    }
    prompt = build_tts_prompt(seg, perf, age_group='child')
    assert 'word-by-word' in prompt.lower()
    assert 'child-like' in prompt.lower()
    assert 'Bu juda muhim gap.' in prompt
    assert 'whisper' in prompt.lower()
    assert 'breathless' in prompt.lower()
    assert 'slowly' in prompt.lower()
    assert 'pause' in prompt.lower()
    assert 'sob' in prompt.lower()


def test_build_tts_payload_separates_3x_from_25():
    seg = {'id': 'seg_01', 'start': 0.0, 'end': 2.0, 'text': 'Salom dostim.'}
    perf = {'events': [{'kind': 'pause', 'start': 0.0, 'end': 0.2}]}
    p38, seed38 = build_tts_payload(seg, perf, 'Zephyr', 'gemini-3.8-flash-tts')
    assert seed38 == '<short pause> Salom dostim.'
    assert 'Speak clearly' not in p38['contents'][0]['parts'][0]['text']
    p25, seed25 = build_tts_payload(seg, perf, 'Zephyr', 'gemini-2.5-flash-preview-tts')
    assert 'Speak clearly' in seed25


def test_decode_tts_audio_rejects_incomplete():
    with pytest.raises(ValueError):
        decode_tts_audio({'candidates': [{'finishReason': 'MAX_TOKENS'}]})
    wav, meta = decode_tts_audio(_pcm_response(4800))
    assert wav.startswith(b'RIFF')
    assert meta['sampleRate'] == 24000
    assert meta['channels'] == 1
    assert meta['durationSeconds'] == 0.2


def test_tts_cache_and_granular_voice_invalidation(tmp_path):
    video = _setup_workspace(tmp_path)
    calls = []

    def fake_generate(root, model, payload):
        voice = payload['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName']
        calls.append(voice)
        return _pcm_response()

    ctx = SimpleNamespace(
        doc={
            'voiceAssignments': {
                'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts'},
                'SPEAKER_02': {'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts'},
            }
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=fake_generate,
    )

    out1 = synthesize(video, ctx)
    assert out1['segmentCount'] == 2
    assert out1['generatedCount'] == 2
    assert out1['cachedCount'] == 0
    assert calls == ['Kore', 'Puck']
    assert (tmp_path / 'tts/seg_01.wav').is_file()
    assert (tmp_path / 'tts/seg_02.wav').is_file()

    # Second run hits disk cache completely
    calls.clear()
    out2 = synthesize(video, ctx)
    assert out2['generatedCount'] == 0
    assert out2['cachedCount'] == 2
    assert calls == []

    # Changing only SPEAKER_01 voice regenerates only seg_01
    ctx.doc['voiceAssignments']['SPEAKER_01']['voice'] = 'Zephyr'
    out3 = synthesize(video, ctx)
    assert out3['generatedCount'] == 1
    assert out3['cachedCount'] == 1
    assert calls == ['Zephyr']


def test_tts_retries_only_failed_segments(tmp_path):
    video = _setup_workspace(tmp_path)
    calls = []
    fail_second = True

    def flaky_generate(root, model, payload):
        voice = payload['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName']
        calls.append(voice)
        if voice == 'Puck' and fail_second:
            raise AIError('Gemini bepul limiti tugadi')
        return _pcm_response()

    ctx = SimpleNamespace(
        doc={
            'voiceAssignments': {
                'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts'},
                'SPEAKER_02': {'voice': 'Puck', 'model': 'gemini-2.5-flash-preview-tts'},
            }
        },
        check_stop=lambda: None,
        report=lambda pct, **kw: None,
        generate=flaky_generate,
    )

    with pytest.raises(AIError):
        synthesize(video, ctx)

    manifest = json.loads((tmp_path / 'tts/manifest.json').read_text(encoding='utf-8'))
    statuses = {s['segmentId']: s['status'] for s in manifest['segments']}
    assert statuses == {'seg_01': 'done', 'seg_02': 'failed'}

    # Retry only regenerates seg_02
    calls.clear()
    fail_second = False
    out = synthesize(video, ctx)
    assert calls == ['Puck']
    assert out['cachedCount'] == 1
    assert out['generatedCount'] == 1


def test_tts_endpoints_and_voice_change_unset(client):
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    job = client.post('/api/jobs', json={}).json()
    uid = job['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'tts').mkdir(exist_ok=True)
        (root / 'tts/manifest.json').write_text('{"segments": []}', encoding='utf-8')
        wav, _ = decode_tts_audio(_pcm_response())
        (root / 'tts/seg_01.wav').write_bytes(wav)
        db.update_one(
            {'jobId': uid},
            {
                '$set': {
                    'status': 'ready',
                    'stageResults': {'translating': {'version': 1}, 'synthesizing_tts': {'version': 1}},
                    'tts': {'segmentCount': 1},
                    'voiceAssignments': {
                        'SPEAKER_01': {'voice': 'Kore', 'model': 'gemini-2.5-flash-preview-tts'}
                    },
                }
            },
        )
        assert client.get(f'/api/jobs/{uid}/tts').status_code == 200
        assert client.get(f'/api/jobs/{uid}/tts/seg_01').status_code == 200
        assert client.get(f'/api/jobs/{uid}/tts/../secret').status_code in (404, 422)

        patch = client.patch(f'/api/jobs/{uid}/voices/SPEAKER_01', json={'voice': 'Puck', 'revision': 0})
        assert patch.status_code == 200
        saved = db.find_one({'jobId': uid})
        assert 'tts' not in saved
        assert 'synthesizing_tts' not in saved['stageResults']

        retry = client.post(f'/api/jobs/{uid}/tts/retry')
        assert retry.status_code == 200
        assert retry.json()['status'] == 'queued'
    finally:
        main.app.state.store.remove(uid)
