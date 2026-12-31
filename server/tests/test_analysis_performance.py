from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.services import frame_extractor as frames
from app.services import separation_service as separation
from app.services import speaker_detection as speakers


@pytest.mark.parametrize('free,failed,expected', [(3, False, 1), (5, False, 1), (5, True, 2)])
def test_local_speaker_task_is_optional_and_consumed_once(tmp_path, monkeypatch, free, failed, expected):
    import torch
    monkeypatch.setattr(speakers.settings, 'audio_device', 'auto')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (free * 1024**3, 6 * 1024**3))
    (tmp_path/'stems').mkdir()
    (tmp_path/'transcripts').mkdir()
    (tmp_path/'transcripts/transcript.json').write_text('{"segments":[]}')
    wav = tmp_path/'stems/voice.wav'
    sf.write(wav, np.zeros(8000), 8000)
    calls = []

    def prepare(files):
        calls.append(tuple(files))
        return (None if failed and len(calls) == 1 else ({}, [])), {}, 1.5

    monkeypatch.setattr(speakers, '_prepare_local', prepare)
    monkeypatch.setattr(speakers, 'verify_speakers_multimodal', lambda *args, **kwargs: None)
    with ExitStack() as stack:
        context = SimpleNamespace(resources=stack, stages=[SimpleNamespace(name='detecting_speakers')],
            report=lambda n: None, check_stop=lambda: None,
            results={'separating_dialogue': {'output': {'parts': [{'dialogue': wav.name}]}}})
        speakers.start_speaker_analysis(context, [(wav, 0., 1.)])
        assert hasattr(context, 'speaker_task') == (free >= 4)
        result = speakers.detect(tmp_path/'input/video.mp4', context)
        assert not hasattr(context, 'speaker_task')
    assert result['analysisPrefetched'] == (free >= 4 and not failed)
    assert len(calls) == expected


def test_feature_cache_is_invalidated_when_voice_spans_change(monkeypatch):
    calls = []
    monkeypatch.setattr(speakers, '_collect_speaker_audio', lambda *args: calls.append(1))
    monkeypatch.setattr(speakers, '_estimate_f0_stats', lambda audio: (125., 120., 20))
    monkeypatch.setattr(speakers, '_extract_speaker_embedding', lambda audio: np.ones(4))
    features = {}
    for end in (1., 1., 2.):
        speakers.refine_speakers_acoustically([1], {'A': {}},
            [dict(start=0., end=end, speakerId='A')], features=features)
    assert len(calls) == 2


def test_decoder_preserves_frame_order_across_batches():
    stream = iter((True, np.full((8, 320, 3), i, np.uint8)) for i in range(25))
    capture = SimpleNamespace(read=lambda: next(stream, (False, None)))
    batches = [frames._read_small_frames(capture) for _ in range(4)]
    assert [len(batch) for batch in batches] == [12, 12, 1, 0]
    assert [frame[0, 0, 0] for batch in batches for frame in batch] == list(range(25))


def test_audio_prefetch_preserves_boundary_samples(tmp_path, monkeypatch):
    (tmp_path/'audio/original').mkdir(parents=True)
    (tmp_path/'stems').mkdir()
    samples = np.linspace(-1, 1, 61 * 8000, dtype='float32')
    sf.write(tmp_path/'audio/original/a.wav', samples, 8000, subtype='FLOAT')
    model = SimpleNamespace(sample_rate=8000,
        separate_numpy=lambda data, sample_rate: {'Vocals': data, 'Instrumental': data})
    monkeypatch.setattr(separation, 'load_separator', lambda: model)
    monkeypatch.setattr(separation, 'device_info', lambda: {})
    context = SimpleNamespace(results={'extracting_audio': {'output': {'parts': [{'file': 'a.wav'}]}}},
                              check_stop=lambda: None, report=lambda n: None)
    output = separation.separate(tmp_path/'input/video.mp4', context)
    for filename in output['parts'][0].values():
        stereo, rate = sf.read(tmp_path/'stems'/filename)
        assert rate == 8000
        np.testing.assert_array_equal(stereo, np.column_stack([samples, samples]))
