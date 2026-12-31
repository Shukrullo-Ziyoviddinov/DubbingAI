from contextlib import ExitStack
from types import SimpleNamespace

import torch
import pytest

from app.services import navoiy_acceleration as accel


@pytest.mark.parametrize('partial', [True, False])
def test_direct_loader_requires_all_buffers_and_skips_base_llm(tmp_path, monkeypatch, partial):
    import sys
    from app.services.navoiy_runtime import _load_joint_model

    (tmp_path / 'cosyvoice2.yaml').write_text('')
    llm = torch.nn.Linear(1, 1)
    llm.register_buffer('scale', torch.ones(1))
    checkpoint = tmp_path / 'uzbek.pt'
    weights = dict(llm.state_dict(), epoch=3)
    weights['bias'] = torch.tensor([8.])
    if partial:
        del weights['scale']
    torch.save(weights, checkpoint)
    torch.save({}, tmp_path/'flow.pt')
    torch.save({'generator.weight': torch.tensor([[2.]])}, tmp_path/'hift.pt')
    engine = SimpleNamespace(llm=llm, flow=torch.nn.Identity(), hift=torch.nn.Linear(1, 1, bias=False),
                             device='cpu')
    factory = lambda *args: engine
    config = dict(sample_rate=24000, llm=None, flow=None, hift=None, get_tokenizer=None,
                  feat_extractor=None, allowed_special=None)
    cv = SimpleNamespace(load_hyperpyyaml=lambda *a, **kw: config, get_model_type=lambda c: factory,
                         CosyVoice2Model=factory, CosyVoice2=SimpleNamespace,
                         CosyVoiceFrontEnd=lambda *a: None)
    monkeypatch.setitem(sys.modules, 'cosyvoice', SimpleNamespace(cli=SimpleNamespace(cosyvoice=cv)))
    monkeypatch.setitem(sys.modules, 'cosyvoice.cli', SimpleNamespace(cosyvoice=cv))
    if partial:
        with pytest.raises(ValueError, match='Partial'):
            _load_joint_model(tmp_path, checkpoint, False)
    else:
        model = _load_joint_model(tmp_path, checkpoint, False)
        assert model.model.llm.bias.item() == 8
        assert model.model.hift.weight.item() == 2
        assert not model.model.llm.training


def test_reference_cache_is_per_tensor_and_lengths_are_private():
    calls = []

    def extract(wav):
        calls.append(id(wav))
        return wav + 1, torch.tensor([3])

    frontend = SimpleNamespace(_extract_speech_feat=extract)
    accel.cache_reference(frontend)
    wav = torch.ones(3)
    feat, length = frontend._extract_speech_feat(wav)
    length.zero_()
    again, length = frontend._extract_speech_feat(wav)
    assert again is feat and length.item() == 3
    frontend._extract_speech_feat(wav.clone())
    assert len(calls) == 2


def test_sampling_matches_seeded_nucleus_and_repetition_recovery():
    with torch.random.fork_rng(devices=[]):
        for seed in range(40):
            torch.random.default_generator.manual_seed(seed)
            scores = torch.randn(128) * (seed % 5)
            probs, ids = scores.softmax(0).sort(descending=True, stable=True)
            total = 0.
            count = 0
            while total < .8 and count < 25:
                total += probs[count]
                count += 1
            before = torch.get_rng_state()
            token = ids[probs[:count].clone().multinomial(1, replacement=True)].item()
            history = [token] if seed % 2 else []
            expected = scores.clone()
            if history:
                expected[token] = -float('inf')
                token = expected.softmax(0).multinomial(1, replacement=True).item()
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            assert accel._ras(scores, history, 25) == token
            assert torch.equal(scores, expected)
            assert torch.equal(after, torch.get_rng_state())


def test_decode_falls_back_for_cpu_long_input_and_capture_failure(monkeypatch):
    class Qwen2LM:
        llm = SimpleNamespace(model=SimpleNamespace(model=torch.nn.Identity()))
        sampling = None

        def inference_wrapper(self, inputs, sampling, minimum, maximum, uuid):
            yield uuid

    attempts = []

    def unavailable(*args):
        attempts.append(True)
        raise RuntimeError('unavailable')

    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: 123)
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda rng, device: attempts.append(rng))
    monkeypatch.setattr(accel._DecodeGraph, '__init__', unavailable)
    lm = Qwen2LM()
    accel.enable_decode_graph(lm)
    for i, (cuda, length) in enumerate([(False, 2), (True, 1024), (True, 3), (True, 2)]):
        inputs = SimpleNamespace(device='cuda', is_cuda=cuda, shape=(1, length))
        assert list(lm.inference_wrapper(inputs, 25, 1, 10, i)) == [i]
    assert attempts == [True, 123]


def test_verifier_reserves_memory_and_releases_on_job_exit(monkeypatch):
    from app.services import speech_verification as sv

    moves = []
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0), parameters=lambda: [],
                            to=moves.append, cpu=lambda: moves.append('cpu'))
    verifier = sv.UzbekVerifier(model, {'[PAD]': 0})
    monkeypatch.setattr(sv.settings, 'audio_device', 'auto')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    with ExitStack() as resources:
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (2**30, 6 * 2**30))
        verifier.accelerate_for_job(resources)
        assert not moves
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (3 * 2**30, 6 * 2**30))
        verifier.accelerate_for_job(resources)
        assert moves == ['cuda']
    assert moves == ['cuda', 'cpu']


def test_verifier_rechecks_free_memory_after_releasing_analysis(monkeypatch):
    from app.services import speech_verification as sv
    moves = []
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0), parameters=lambda: [],
                            to=moves.append, cpu=lambda: moves.append('cpu'))
    verifier = sv.UzbekVerifier(model, {'[PAD]': 0})
    monkeypatch.setattr(sv.settings, 'audio_device', 'auto')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    free = iter([1, 1, 1, 1, 1, 3])
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (next(free)*2**30, 6*2**30))
    with ExitStack() as resources:
        for _ in range(2):
            verifier.accelerate_for_job(resources, release_if_needed=lambda: moves.append('release'))
    assert moves == ['release', 'release', 'cuda', 'cpu']


def test_reference_embedding_reused_only_for_same_tensor(monkeypatch):
    from app.services import navoiy_tts as tts
    calls = []
    monkeypatch.setattr(tts, '_extract_speaker_embedding', lambda x: calls.append(x) or len(calls))
    wav = torch.ones(1, 80)
    assert tts._reference_embedding(wav) == tts._reference_embedding(wav) == 1
    assert tts._reference_embedding(wav.clone()) == 2
    tts._reference_embedding.cache_clear()


def test_sync_reuses_only_identical_rejected_navoiy_edits(monkeypatch, tmp_path):
    from app.services import synchronization as sync

    (tmp_path / 'tts').mkdir()
    calls = []
    monkeypatch.setattr(sync.settings, 'gemini_translation_model', 'test')
    monkeypatch.setattr(sync.sf, 'info', lambda path: SimpleNamespace(duration=3.))
    monkeypatch.setattr(sync, 'timing_edit_allowed', lambda *args: True)
    monkeypatch.setattr(sync, 'prepare_take', lambda *args: (
        'key', lambda: (calls.append(1), {'verification': {'needsReview': True}})))
    response = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [
        {'text': '{"segmentId":"seg_01","shortText":"Keldim.","note":""}'}]}}]}
    for model in ['navoiy-tts', 'navoiy-tts', 'gemini', 'gemini']:
        context = SimpleNamespace(doc={}, generate=lambda *args: response)
        result = sync._condense_and_resynthesize(
            tmp_path, context, {'id': 'seg_01', 'text': 'Men keldim.'}, None,
            {'model': model}, 1., [], [])
        assert not result[-1]
    assert len(calls) == 3


def test_flow_mask_is_local_and_keeps_padding_behavior(monkeypatch):
    class CausalConditionalDecoder:
        def forward(self, mask, static=0):
            return add_optional_chunk_mask(None, mask, False, False, 0, static, -1)

    original = lambda *args: 'original'
    monkeypatch.setitem(globals(), 'add_optional_chunk_mask', original)
    estimator = CausalConditionalDecoder()
    decoder = SimpleNamespace(estimator=estimator, forward_estimator=lambda *a, **kw: 'normal')
    accel.enable_flow_graph(decoder)
    mask = torch.tensor([[[False, False], [False, True]]])
    assert estimator.forward(mask).tolist() == [[[True, True], [False, True]]]
    assert estimator.forward(mask, 2) == 'original'
    assert CausalConditionalDecoder().forward(mask) == 'original'
    assert decoder.forward_estimator(mask, None, None, None, None, None) == 'normal'


def test_flow_graph_reuses_only_the_same_buffers(monkeypatch):
    from contextlib import nullcontext

    class CausalConditionalDecoder:
        def forward(self):
            pass

    monkeypatch.setitem(globals(), 'add_optional_chunk_mask', lambda *a: None)
    calls = []
    stream = SimpleNamespace(wait_stream=lambda _: None)
    graph = SimpleNamespace(capture_begin=lambda **kw: None, capture_end=lambda: None,
                            replay=lambda: calls.append('replay'))
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', lambda: graph)
    streams = []
    monkeypatch.setattr(torch.cuda, 'Stream', lambda **kw: streams.append(kw) or stream)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    decoder = SimpleNamespace(estimator=CausalConditionalDecoder(),
                              forward_estimator=lambda *a, **kw: calls.append('estimate'))
    accel.enable_flow_graph(decoder)
    x = SimpleNamespace(is_cuda=True, device='cuda')
    args = (x, object(), object(), object(), object(), object())
    for _ in range(3):
        decoder.forward_estimator(*args)
    second = args[:-1] + (object(),)
    for _ in range(2):
        decoder.forward_estimator(*second)
    assert calls == ['estimate', 'estimate', 'replay', 'replay', 'estimate', 'estimate', 'replay']
    assert streams == [{'device':'cuda'}]
