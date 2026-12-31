import numpy as np
import pytest

from app.services import speaker_detection as d
from app.services.voice_manager import cast, VOICE_PROFILES


def turn(sid, a, b):
    return dict(speakerId=sid, start=a, end=b, uncertain=False)


def test_overlap_excluded_from_profiles_and_flagged():
    turns = [turn('a', 0, 4), turn('b', 1, 3)]
    clean = d._exclusive_turns(turns)
    assert clean == [turn('a', 0, 1), turn('a', 3, 4)]
    seg = dict(start=1, end=3)
    d._assign_segment(seg, turns, clean)
    assert seg['speakerUncertain'] and set(seg['speakerIds']) == {'a', 'b'}


def test_boundary_spill():
    turns = [turn('a', 0, 1.07), turn('b', 1.07, 4)]
    seg = dict(start=1, end=4)
    d._assign_segment(seg, turns, d._exclusive_turns(turns))
    assert seg['speakerIds'] == ['b'] and not seg['speakerUncertain']


def test_sequential_fragment_matches_independent_voice(monkeypatch):
    turns = [turn('a', 0, 2), turn('b', 2, 3.4), turn('a', 3.4, 4)]
    seg = dict(start=2, end=4)
    d._assign_segment(seg, turns, d._exclusive_turns(turns))
    monkeypatch.setattr(d, 'read_clip', lambda files, a, b: [1., 0.] if b == 4 else [0., 1.])
    monkeypatch.setattr(d, '_collect_speaker_audio', lambda *args, **kw: [1., 0.])
    monkeypatch.setattr(d, '_estimate_f0_stats', lambda clip: (155, 145, 30))
    monkeypatch.setattr(d, '_extract_speaker_embedding', np.array)
    d._reassign_gender_mismatched_segments([1], {'a': {}, 'b': {}}, turns, [seg])
    assert seg['speakerIds'] == ['a', 'b'] and seg['speakerUncertain']


@pytest.mark.parametrize('cue,expected,unsure', [
    ([1., 0.], 'a', False), ([0., 1.], 'b', False), ([.71, .7], 'a', True),
])
def test_short_high_pitch_needs_independent_match(monkeypatch, cue, expected, unsure):
    turns = [turn('a', 0, 1), turn('a', 2, 4), turn('b', 5, 7)]
    seg = dict(start=0, end=1, speakerIds=['a'])
    def collect(files, refs, sid, max_seconds):
        assert all(t['start'] >= 2 for t in refs)
        return [1., 0.] if sid == 'a' else [0., 1.]
    monkeypatch.setattr(d, '_collect_speaker_audio', collect)
    monkeypatch.setattr(d, 'read_clip', lambda *args: cue)
    monkeypatch.setattr(d, '_estimate_f0_stats', lambda clip: (222, 200, 30))
    monkeypatch.setattr(d, '_extract_speaker_embedding', np.array)
    reg = {'a': dict(gender='male'), 'b': dict(gender='female')}
    d._reassign_gender_mismatched_segments([1], reg, turns, [seg])
    assert seg['speakerIds'] == [expected] and seg['speakerUncertain'] == unsure


def test_cast_keeps_gender_when_voices_run_out():
    result = cast([dict(id=str(i), gender='female') for i in range(32)], {}, 'model')
    assert all(VOICE_PROFILES[v['voice']][0] == 'female' for v in result.values())


def test_recast_only_automatic(monkeypatch):
    from app.services import navoiy_tts
    monkeypatch.setattr(navoiy_tts, 'all_navoiy_voices',
                        lambda: {'m': dict(gender='male'), 'f': dict(gender='female')})
    old = {'a': dict(voice='m', source='suggested'), 'b': dict(voice='m', source='manual')}
    result = cast([dict(id=k, gender='female') for k in old], old, 'model', 'navoiy', {'female': 'm'})
    assert result['a']['voice'] == 'f' and result['b'] == old['b']
