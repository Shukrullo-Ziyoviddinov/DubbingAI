from types import SimpleNamespace
import numpy as np
import soundfile as sf
from app.services import separation_service as service


def test_multichannel_downmix_and_finite_outputs(tmp_path, monkeypatch):
    (tmp_path/'audio/original').mkdir(parents=True)
    (tmp_path/'stems').mkdir()
    samples = np.ones((4800, 6), dtype='float32') * .1
    sf.write(tmp_path/'audio/original/source.wav', samples, 48000, subtype='FLOAT')
    model = SimpleNamespace(sample_rate=44100,
        separate_numpy=lambda data, sample_rate: {'Vocals': data*.75, 'Instrumental': data*.25})
    monkeypatch.setattr(service, 'load_separator', lambda: model)
    monkeypatch.setattr(service, 'device_info', lambda: {'device':'cpu'})
    context = SimpleNamespace(results={'extracting_audio': {'output': {'parts': [{'file':'source.wav'}]}}},
                              check_stop=lambda: None, report=lambda n: None)
    result = service.separate(tmp_path/'input/video.mp4', context)
    assert result['channels'] == 2 and result['listeningReviewRequired']
    output = sf.read(tmp_path/'stems'/result['parts'][0]['dialogue'])[0]
    assert output.shape == (4410, 2) and np.isfinite(output).all()
