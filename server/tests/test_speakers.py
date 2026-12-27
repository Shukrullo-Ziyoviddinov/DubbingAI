import numpy as np
import pytest
from app.services import speaker_detection
from app.services.speaker_detection import Diarization, integrate, refine_speakers_acoustically


def test_short_pitch_change_does_not_split_same_voice(monkeypatch):
    turns = [dict(start=0, end=2), dict(start=3, end=4)]
    monkeypatch.setattr(speaker_detection, '_collect_speaker_audio', lambda f, ts, s: ts)
    monkeypatch.setattr(speaker_detection, '_extract_speaker_embedding', lambda ts: np.array([1., 0.]))
    assert speaker_detection._same_voice_across_pitch_change([], turns, 'a', turns[1:])


def test_stable_ids_and_uncertainty():
    registry,turns={},[]
    first=Diarization.model_validate(dict(voices=[dict(label='NEW_1',description='Low pitch')],turns=[
        dict(start=1,end=3,label='NEW_1',uncertain=False)]))
    integrate(first,registry,turns,0,10)
    second=Diarization.model_validate(dict(voices=[],turns=[
        dict(start=0,end=2,label='SPEAKER_01',uncertain=False),
        dict(start=1,end=3,label='UNKNOWN',uncertain=True)]))
    integrate(second,registry,turns,60,10)
    assert len(registry)==1 and turns[1]['speakerId']=='SPEAKER_01'
    assert turns[1]['start']==60 and turns[2]['speakerId'] is None


def test_invalid_model_result_is_not_saved():
    registry,turns={},[]
    result=Diarization.model_validate(dict(voices=[],turns=[
        dict(start=4,end=3,label='UNKNOWN',uncertain=False)]))
    with pytest.raises(ValueError):integrate(result,registry,turns,0,5)
    assert registry=={} and turns==[]


def test_acoustic_gender_correction_and_duplicate_merge(monkeypatch):
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    male_wave = 0.2 * np.sin(2 * np.pi * 115.0 * t)
    female_wave = 0.2 * np.sin(2 * np.pi * 230.0 * t)

    registry = {
        'SPEAKER_01': {'id': 'SPEAKER_01', 'gender': 'female', 'ageGroup': 'adult', 'reference': {'start': 0.0, 'end': 1.5}},
        'SPEAKER_02': {'id': 'SPEAKER_02', 'gender': 'male', 'ageGroup': 'young', 'reference': {'start': 2.0, 'end': 3.5}},
        'SPEAKER_03': {'id': 'SPEAKER_03', 'gender': 'male', 'ageGroup': 'adult', 'reference': {'start': 62.0, 'end': 63.5}},
    }
    turns = [
        {'start': 0.0, 'end': 1.5, 'speakerId': 'SPEAKER_01', 'uncertain': False},
        {'start': 2.0, 'end': 3.5, 'speakerId': 'SPEAKER_02', 'uncertain': False},
        {'start': 62.0, 'end': 63.5, 'speakerId': 'SPEAKER_03', 'uncertain': False},
    ]

    def fake_collect(_files, _turns, sid, max_seconds=10.0):
        return female_wave if sid == 'SPEAKER_02' else male_wave

    emb_male = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_female = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(speaker_detection, '_collect_speaker_audio', fake_collect)
    monkeypatch.setattr(
        speaker_detection,
        '_extract_speaker_embedding',
        lambda samples, sr=16000: emb_female if np.allclose(samples, female_wave) else emb_male,
    )

    refine_speakers_acoustically([('dummy.wav', 0.0, 70.0)], registry, turns)
    assert registry['SPEAKER_01']['gender'] == 'male'
    assert registry['SPEAKER_02']['gender'] == 'female'
    assert 'SPEAKER_03' not in registry
    assert turns[2]['speakerId'] == 'SPEAKER_01'


def test_integrate_never_reuses_id_across_genders():
    registry, turns = {}, []
    first = Diarization.model_validate(dict(
        voices=[dict(label='NEW_1', description='Young man', gender='male', ageGroup='young')],
        turns=[dict(start=0.5, end=3.5, label='NEW_1', uncertain=False)],
    ))
    integrate(first, registry, turns, 0, 60)
    second = Diarization.model_validate(dict(
        voices=[dict(label='SPEAKER_01', description='Young woman', gender='female', ageGroup='young')],
        turns=[dict(start=2.0, end=5.0, label='SPEAKER_01', uncertain=False)],
    ))
    integrate(second, registry, turns, 60, 60)
    assert len(registry) == 2
    assert registry['SPEAKER_01']['gender'] == 'male'
    assert registry['SPEAKER_02']['gender'] == 'female'
    assert turns[1]['speakerId'] == 'SPEAKER_02'


def test_verify_speakers_multimodal_acoustic_f0_veto(tmp_path, monkeypatch):
    sr = 16000
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False, dtype=np.float32)
    baritone_male = 0.25 * np.sin(2 * np.pi * 120.0 * t)
    registry = {
        'SPEAKER_05': {
            'id': 'SPEAKER_05',
            'gender': 'male',
            'ageGroup': 'adult',
            'reference': {'start': 0.0, 'end': 2.5},
        }
    }
    turns = [{'start': 0.0, 'end': 2.5, 'speakerId': 'SPEAKER_05', 'uncertain': False}]
    monkeypatch.setattr(speaker_detection, '_collect_speaker_audio', lambda *_a, **_k: baritone_male)

    class FakeCtx:
        def generate(self, *_a, **_k):
            return {
                'candidates': [{
                    'finishReason': 'STOP',
                    'content': {'parts': [{'text': '{"speakers":[{"speakerId":"SPEAKER_05","gender":"female","ageGroup":"adult"}]}'}]},
                }]
            }

    speaker_detection.verify_speakers_multimodal(tmp_path / 'v.mp4', tmp_path, [('d.wav', 0.0, 5.0)], registry, FakeCtx(), turns=turns)
    assert registry['SPEAKER_05']['gender'] == 'male'
