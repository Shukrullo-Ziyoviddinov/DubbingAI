import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.schemas.job import Job, JobInput
from app.services import navoiy_runtime, navoiy_tts, quality_control, synchronization, tts, voice_manager


@pytest.fixture(autouse=True)
def isolate_mock_speech(monkeypatch):
    # The fake waveform has no spoken words. Test verification separately.
    monkeypatch.setattr(navoiy_tts.settings, 'navoiy_verification', 'off')


def _speech_tensor():
    import torch
    # Non-silent, with quiet edges, so the mock represents a valid take.
    return torch.nn.functional.pad(torch.full((1, 12000), 0.1), (1200, 2400))


def _make_wav_bytes(duration_s: float = 0.5, sr: int = 24000) -> bytes:
    samples = (np.sin(2 * np.pi * 220 * np.arange(int(duration_s * sr)) / sr) * 0.2 * 32767).astype('<i2')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _setup_workspace(tmp_path: Path) -> Path:
    root = tmp_path / 'job1'
    (root / 'stems').mkdir(parents=True)
    (root / 'transcripts').mkdir(parents=True)
    (root / 'translated').mkdir(parents=True)

    sr = 24000
    t = np.linspace(0, 4.0, int(4.0 * sr), endpoint=False, dtype=np.float32)
    sf.write(str(root / 'stems' / 'part_000_dialogue.wav'), 0.1 * np.sin(2 * np.pi * 300 * t), sr)

    speakers = [
        {'id': 'SPK_1', 'name': 'Speaker 1', 'gender': 'female', 'ageGroup': 'young', 'description': 'Young woman', 'reference': {'start': 0.2, 'end': 2.5}},
        {'id': 'SPK_2', 'name': 'Speaker 2', 'gender': 'male', 'ageGroup': 'child', 'description': 'Young boy', 'reference': {'start': 1.5, 'end': 3.5}},
    ]
    (root / 'transcripts' / 'speakers.json').write_text(json.dumps({'speakers': speakers}), encoding='utf-8')
    (root / 'transcripts' / 'emotions.json').write_text(
        json.dumps({'performances': [{'segmentId': 'seg_001', 'emotion': 'excited', 'delivery': 'shouting', 'pace': 'fast', 'energy': 'high'}]}),
        encoding='utf-8',
    )
    (root / 'translated' / 'dialogue_uz.json').write_text(
        json.dumps({
            'segments': [
                {'id': 'seg_001', 'start': 0.2, 'end': 2.0, 'speakerIds': ['SPK_1'], 'text': "To'yga boramiz!"},
                {'id': 'seg_002', 'start': 2.1, 'end': 3.6, 'speakerIds': ['SPK_2'], 'text': "Salom do'stim"},
            ]
        }),
        encoding='utf-8',
    )
    return root


def test_job_schema_accepts_tts_provider():
    data = JobInput(sourceLanguage='en', targetLanguage='uz', ttsProvider='navoiy')
    job = Job.create(data)
    assert job.ttsProvider == 'navoiy'


@pytest.mark.parametrize('emotion, preset', [
    ('anger', 'angry'), ('sadness', 'sad'), ('surprise', 'surprised'),
    ('fear', 'scared'), ('excitement', 'excited'), ('sarcasm', 'sarcastic'),
])
def test_performance_schema_maps_to_real_presets(monkeypatch, emotion, preset):
    monkeypatch.setattr(navoiy_tts, '_load_emotion_presets', lambda: {preset: 'target'})
    perf = {'emotion': emotion, 'delivery': ['normal'], 'speed': 'normal'}
    assert navoiy_tts.build_navoiy_instruction(perf) == 'target<|endofprompt|>'


def test_performance_cues_respect_line_and_markup():
    text = 'Siz meni rostdan sevasizmi?'
    line = dict(start=30, end=34, text=text, annotatedText=f'[g‘amgin]{text}[/g‘amgin]')
    perf = dict(events=[
        dict(kind='breath', start=30, end=30.3),
        dict(kind='pause', start=31.8, end=32.3),
        dict(kind='laugh', start=35, end=36),
    ])
    result = navoiy_tts.prepare_navoiy_text(line, perf)
    spans = navoiy_tts.parse_navoiy_emotion_spans(result)
    assert spans == [('[breath] Siz meni... rostdan sevasizmi?', "g'amgin")]
    line['annotatedText'] = '[breath] ' + text
    assert navoiy_tts.prepare_navoiy_text(line, perf).count('[breath]') == 1


def test_navoiy_retries_silence_and_respects_speed(tmp_path, monkeypatch):
    import torch

    ref = tmp_path / 'ref.wav'
    ref.write_bytes(_make_wav_bytes(2.0, 16000))
    calls = []

    class Model:
        def inference_instruct2(self, text, instruction, prompt, **kwargs):
            assert torch.is_inference_mode_enabled()
            calls.append((torch.initial_seed(), kwargs['speed']))
            yield {'tts_speech': torch.zeros((1, 12000)) if len(calls) == 1 else _speech_tensor()}

    monkeypatch.setattr(navoiy_tts, 'load_navoiy_tts', Model)
    raw, meta = navoiy_tts.synthesize_navoiy_segment('Salom!', ref, {'speed': 'slow'}, seed=10)
    assert calls == [(10, .96), (11, .96)]
    assert meta['retries'] == 1 and not meta['audioWarnings']
    assert sf.info(io.BytesIO(raw)).duration == meta['durationSeconds']
    monkeypatch.setattr(navoiy_tts, '_synthesize_single_span', lambda *args: np.zeros(24000))
    with pytest.raises(RuntimeError, match='no usable speech'):
        navoiy_tts.synthesize_navoiy_segment('Salom!', ref)


def test_dropouts_and_unfinished_endings_are_flagged():
    sound = np.full(6000, .12, dtype=np.float32)
    broken = np.concatenate([sound, np.zeros(30000), sound])
    _, warnings = navoiy_tts._check_take(broken, 'Gapiryapman.', 24000)
    assert {'abrupt_ending', 'long_internal_gap'} <= set(warnings)
    _, warnings = navoiy_tts._check_take(broken, 'Men... men...', 24000)
    assert 'long_internal_gap' not in warnings


def test_adult_role_does_not_get_child_voice_for_variety():
    pool = {'a': dict(gender='female', ageGroup='adult'), 'b': dict(gender='female', ageGroup='child')}
    assert voice_manager._pick_navoiy_voice(pool, {'a'}, 'female', 'unknown') == 'a'


def test_voice_manager_assign_navoiy_preserves_gender_and_child_pitch():
    saved = {}
    ctx = SimpleNamespace(
        doc={'ttsProvider': 'navoiy', 'voiceAssignments': {}},
        results={
            'detecting_speakers': {
                'output': {
                    'speakers': [
                        {'id': 'SPK_1', 'gender': 'female', 'ageGroup': 'young', 'description': 'Young woman'},
                        {'id': 'SPK_2', 'gender': 'male', 'ageGroup': 'child', 'description': 'Boy under 10'},
                    ]
                }
            }
        },
        save=lambda **kw: saved.update(kw),
    )
    out = voice_manager.assign(Path('dummy'), ctx)
    assert out['provider'] == 'navoiy'
    assert out['manualReviewRequired'] is False
    assignments = saved['voiceAssignments']
    assert assignments['SPK_1']['model'] == 'navoiy-tts'
    assert assignments['SPK_1']['gender'] == 'female'
    assert assignments['SPK_2']['pitchShiftSemitones'] == 2.5


def test_synthesize_navoiy_zero_gemini_calls_and_caches(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path)
    calls = []
    gemini_calls = []

    class FakeModel:
        sample_rate = 24000

        def inference_instruct2(self, text, instruction, prompt_speech_16k, stream=False):
            calls.append((text, instruction, tuple(prompt_speech_16k.shape)))
            return [{'tts_speech': _speech_tensor()}]

    monkeypatch.setattr(navoiy_tts, 'load_navoiy_tts', lambda: FakeModel())

    ctx = SimpleNamespace(
        doc={
            'ttsProvider': 'navoiy',
            'voiceAssignments': {
                'SPK_1': {'voice': 'SPK_1', 'model': 'navoiy-tts', 'gender': 'female', 'ageGroup': 'young', 'pitchShiftSemitones': 0.0},
                'SPK_2': {'voice': 'SPK_2', 'model': 'navoiy-tts', 'gender': 'male', 'ageGroup': 'child', 'pitchShiftSemitones': 2.5},
            },
        },
        check_stop=lambda: None,
        report=lambda pct: None,
        generate=lambda *a, **kw: gemini_calls.append(a),
    )

    res1 = tts.synthesize(root / 'tts' / 'manifest.json', ctx)
    assert len(gemini_calls) == 0
    assert len(calls) == 2
    assert '<|endofprompt|>' in calls[0][1]
    assert '<|endofprompt|>' in calls[1][1]
    assert (root / 'tts' / 'refs' / 'SPK_1.wav').is_file()
    assert (root / 'tts' / 'refs' / 'SPK_2.wav').is_file()

    # Preset voice resolution & deterministic seed
    ref_preset, seed_preset = navoiy_tts.resolve_navoiy_reference('navoiy_female_young', 'SPK_1', {'SPK_1': root / 'tts' / 'refs' / 'SPK_1.wav'})
    assert seed_preset == 2026
    assert ref_preset.name in ('warm_agent.wav', 'SPK_1.wav')

    manifest = json.loads((root / 'tts' / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['provider'] == 'navoiy'

    # Second run hits cache without calling Navoiy or Gemini
    res2 = tts.synthesize(root / 'tts' / 'manifest.json', ctx)
    assert res2['cachedCount'] == 2
    assert len(calls) == 2
    assert len(gemini_calls) == 0
    # A timing edit can leave old tags on disk. A stale annotatedText must never win.
    script = root / 'translated/dialogue_uz.json'
    data = json.loads(script.read_text(encoding='utf-8'))
    line = data['segments'][0]
    line['annotatedText'] = line['text']
    line['text'] = 'Boramiz!'
    script.write_text(json.dumps(data), encoding='utf-8')
    assert tts.synthesize(script, ctx)['generatedCount'] == 1
    assert calls[-1][0] == 'Boramiz!'
    perf = root / 'transcripts/emotions.json'
    data = json.loads(perf.read_text(encoding='utf-8'))
    data['performances'][0]['speed'] = 'slow'
    perf.write_text(json.dumps(data), encoding='utf-8')
    assert tts.synthesize(script, ctx)['generatedCount'] == 1
    assert not gemini_calls
    lexicon = root / 'pronunciation.json'
    monkeypatch.setattr(navoiy_tts.settings, 'navoiy_lexicon', lexicon)
    lexicon.write_text(json.dumps({'Boramiz': 'Borammiz'}), encoding='utf8')
    assert tts.synthesize(script, ctx)['generatedCount'] == 1
    assert calls[-1][0] == 'Borammiz!'
    assert json.loads(script.read_text(encoding='utf8'))['segments'][0]['text'] == 'Boramiz!'
    script_data = json.loads(script.read_text(encoding='utf8'))
    script_data['segments'][1]['takeRevision'] = 1
    script.write_text(json.dumps(script_data), encoding='utf8')
    assert tts.synthesize(script, ctx)['generatedCount'] == 1
    assert tts.synthesize(script, ctx)['cachedCount'] == 2


def test_qc_repair_and_sync_condense_route_to_navoiy(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path)
    (root / 'tts').mkdir(parents=True, exist_ok=True)
    (root / 'sync' / 'segments').mkdir(parents=True, exist_ok=True)
    (root / 'tts' / 'seg_001.wav').write_bytes(_make_wav_bytes(0.5))

    navoiy_calls = []
    gemini_tts_calls = []

    monkeypatch.setattr(
        navoiy_tts,
        'synthesize_navoiy_segment',
        lambda text, ref_wav, perf=None, gender='unknown', age_group='unknown', seed=1986: (
            navoiy_calls.append((text, Path(ref_wav).name, gender, age_group, seed)) or (_make_wav_bytes(0.4), {'durationSeconds': 0.4})
        ),
    )
    monkeypatch.setattr(quality_control, 'time_stretch', lambda src, dst, tempo, pitch_semitones=0.0: dst.write_bytes(src.read_bytes()))

    ctx = SimpleNamespace(
        doc={
            'ttsProvider': 'navoiy',
            'voiceAssignments': {'SPK_1': {'voice': 'SPK_1', 'model': 'navoiy-tts', 'gender': 'female', 'ageGroup': 'young'}},
        },
        generate=lambda r, model, payload: gemini_tts_calls.append(model),
    )
    repaired = quality_control._repair_segment(
        root, ctx, {'id': 'seg_001', 'start': 0.2, 'end': 1.2, 'text': 'Salom'}, None, 'SPK_1', 'navoiy-tts', [], age_group='young', gender='female'
    )
    assert repaired is True
    assert len(navoiy_calls) == 1
    assert len(gemini_tts_calls) == 0


def test_missing_navoiy_weights_raises_explicit_error(tmp_path, monkeypatch):
    navoiy_runtime.load_navoiy_tts.cache_clear()
    monkeypatch.setattr(navoiy_runtime.settings, 'navoiy_model_dir', tmp_path / 'missing_navoiy')
    with pytest.raises(RuntimeError, match='Navoiy TTS model directory not found'):
        navoiy_runtime.load_navoiy_tts()
    navoiy_runtime.load_navoiy_tts.cache_clear()


def test_custom_admin_navoiy_voice_lifecycle_and_casting(tmp_path, monkeypatch):
    monkeypatch.setattr(navoiy_tts.settings, 'navoiy_model_dir', tmp_path / 'navoiy_custom_test')
    raw = _make_wav_bytes(duration_s=2.2, sr=24000)
    entry = navoiy_tts.save_custom_navoiy_voice('Sardor Diktor', 'male', 'young', raw, suffix='.wav')
    vid = entry['id']
    assert vid.startswith('custom_')
    assert entry['durationSeconds'] >= 1.5
    assert navoiy_tts.custom_voice_audio_path(vid).is_file()
    assert vid in navoiy_tts.all_navoiy_voices()

    casted = voice_manager.cast(
        [{'id': 'SPK_1', 'gender': 'male', 'ageGroup': 'young', 'description': 'Hero'}],
        {},
        'navoiy-tts',
        provider='navoiy',
        defaults={'male': vid},
    )
    assert casted['SPK_1']['voice'] == vid

    ref_path, seed = navoiy_tts.resolve_navoiy_reference(vid, 'SPK_1', {})
    assert ref_path.name == f'{vid}.wav'
    assert seed == entry['seed']

    assert navoiy_tts.delete_custom_navoiy_voice(vid) is True
    assert navoiy_tts.custom_voice_audio_path(vid) is None


def test_navoiy_inline_emotion_spans_and_special_tokens(tmp_path, monkeypatch):
    spans = navoiy_tts.parse_navoiy_emotion_spans(
        "[xursand]Salom do'stim![/xursand] [pichirlab]Hozir ketamiz [laughter][/pichirlab]"
    )
    assert spans == [("Salom do'stim!", 'xursand'), ('Hozir ketamiz [laughter]', 'pichirlab')]
    assert '[laughter]' in navoiy_tts.normalize_uzbek_text('Hozir ketamiz [laughter]')
    assert navoiy_tts.normalize_uzbek_text('Lekin Petra, juda ajoyibsan-da.') == 'Lekin Petra, juda ajoyibsanda.'
    assert navoiy_tts.normalize_uzbek_text('Erimni boqishim kerak-da.') == 'Erimni boqishim kerakda.'

    ref = tmp_path / 'ref.wav'
    ref.write_bytes(_make_wav_bytes(2.0, sr=16000))
    calls = []

    class FakeModel:
        sample_rate = 24000

        def inference_instruct2(self, text, instruction, prompt_speech_16k, stream=False, speed=1.0, text_frontend=False):
            calls.append((text, instruction))
            return [{'tts_speech': _speech_tensor()}]

    monkeypatch.setattr(navoiy_tts, 'load_navoiy_tts', lambda: FakeModel())
    wav, meta = navoiy_tts.synthesize_navoiy_segment(
        "[xursand]Salom do'stim![/xursand] [pichirlab]Hozir ketamiz.[/pichirlab]",
        ref,
    )
    assert meta['spanCount'] == 2
    assert len(calls) == 2
    assert 'happy' in calls[0][1].lower()
    assert 'whisper' in calls[1][1].lower()
    assert len(wav) > 44
    mehribon_inst = navoiy_tts.build_navoiy_instruction({'emotion': 'mehribon'})
    assert 'warm' in mehribon_inst.lower()
    assert 'slow pacing' not in mehribon_inst.lower()


def test_enabled_navoiy_voice_pool_multi_speaker_casting(tmp_path, monkeypatch):
    model_dir = tmp_path / 'navoiy_pool_test'
    (model_dir / 'demo').mkdir(parents=True)
    (model_dir / 'demo' / 'male_announcer.wav').write_bytes(_make_wav_bytes(2.0, sr=16000))
    monkeypatch.setattr(navoiy_tts.settings, 'navoiy_model_dir', model_dir)

    assert navoiy_tts.navoiy_voice_audio_path('navoiy_male_young').name == 'male_announcer.wav'

    custom_m = navoiy_tts.save_custom_navoiy_voice('Katta Erkak', 'male', 'adult', _make_wav_bytes(2.2, sr=16000))
    custom_f = navoiy_tts.save_custom_navoiy_voice('Yosh Qiz', 'female', 'young', _make_wav_bytes(2.2, sr=16000))

    saved = navoiy_tts.set_enabled_navoiy_voices([
        'navoiy_male_young',
        custom_m['id'],
        custom_f['id'],
        'navoiy_female_mature',
        'navoiy_child',
    ])
    assert set(saved) == {'navoiy_male_young', custom_m['id'], custom_f['id'], 'navoiy_female_mature', 'navoiy_child'}

    speakers = [
        {'id': 'SPK_M1', 'gender': 'male', 'ageGroup': 'young'},
        {'id': 'SPK_M2', 'gender': 'male', 'ageGroup': 'adult'},
        {'id': 'SPK_F1', 'gender': 'female', 'ageGroup': 'young'},
        {'id': 'SPK_F2', 'gender': 'female', 'ageGroup': 'adult'},
        {'id': 'SPK_C1', 'gender': 'unknown', 'ageGroup': 'child'},
    ]
    assigned = voice_manager.cast(speakers, {}, 'navoiy-tts', provider='navoiy', defaults={'male': 'auto', 'female': 'auto'})
    assert assigned['SPK_M1']['voice'] == 'navoiy_male_young'
    assert assigned['SPK_M2']['voice'] == custom_m['id']
    assert assigned['SPK_F1']['voice'] == custom_f['id']
    assert assigned['SPK_F2']['voice'] == 'navoiy_female_mature'
    assert assigned['SPK_C1']['voice'] == 'navoiy_child'

    job_multi = JobInput(
        sourceLanguage='en',
        targetLanguage='uz',
        ttsProvider='navoiy',
        navoiyVoices={'male': ['navoiy_male_young', custom_m['id']], 'female': [custom_f['id'], 'navoiy_female_mature']},
    )
    assigned_multi = voice_manager.cast(
        speakers[:4], {}, 'navoiy-tts', provider='navoiy', defaults=job_multi.navoiyVoices
    )
    assert assigned_multi['SPK_M1']['voice'] == 'navoiy_male_young'
    assert assigned_multi['SPK_M2']['voice'] == custom_m['id']
    assert assigned_multi['SPK_F1']['voice'] == custom_f['id']
    assert assigned_multi['SPK_F2']['voice'] == 'navoiy_female_mature'


@pytest.mark.parametrize('edit', [False, True])
def test_reviewed_dialogue_overlaps_translation_and_rechecks_key(tmp_path, monkeypatch, edit):
    from threading import Event
    from app.workers import dubbing_worker as worker

    root = _setup_workspace(tmp_path)
    path = root / 'input/video.mp4'
    script = root / 'translated/dialogue_uz.json'
    lines = json.loads(script.read_text(encoding='utf-8'))['segments']
    calls = []
    rendered = Event()

    def synthesize(**kwargs):
        calls.append(kwargs['text'])
        rendered.set()
        return _make_wav_bytes(), {'durationSeconds': .5}

    def translate(path, ctx, *, on_reviewed):
        on_reviewed(lines[:1])
        assert rendered.wait(10)
        return {'segmentCount': 2}

    monkeypatch.setattr(worker, '_warm_speech', lambda provider: None)
    monkeypatch.setattr(worker, 'translate', translate)
    monkeypatch.setattr(navoiy_tts, 'synthesize_navoiy_segment', synthesize)
    ctx = SimpleNamespace(
        doc={'ttsProvider': 'navoiy', 'voiceAssignments': {
            speaker: {'voice': speaker, 'model': 'navoiy-tts'} for speaker in ['SPK_1', 'SPK_2']}},
        results={'detecting_speakers': {'output': {'speakers': []}}},
        check_stop=lambda: None, report=lambda pct: None)
    assert worker.translate_and_warm(path, ctx)['earlySpeechCount'] == 1
    if edit:
        lines[0]['text'] = 'Yangi gap.'
        script.write_text(json.dumps({'segments': lines}), encoding='utf-8')
    assert tts.synthesize(path, ctx)['generatedCount'] == 2
    assert len(calls) == (3 if edit else 2)
    assert not ctx.early_speech
