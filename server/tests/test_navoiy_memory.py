from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from app.services import navoiy_memory as memory
from app.services.speech_verification import UzbekVerifier


class Model:
    config = SimpleNamespace(pad_token_id=0)
    device = torch.device('cpu')
    fail = False

    def parameters(self):
        return [SimpleNamespace(numel=lambda: 300 * memory.MIB, element_size=lambda: 4)]

    def buffers(self):
        return []

    def to(self, device):
        self.device = torch.device(device)
        if self.fail:
            raise torch.cuda.OutOfMemoryError()

    def cpu(self):
        self.device = torch.device('cpu')


@pytest.fixture
def session(monkeypatch):
    state = SimpleNamespace(free=3000, now=0)
    monkeypatch.setattr(memory.settings, 'audio_device', 'auto')
    monkeypatch.setattr(memory, 'monotonic', lambda: state.now)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 2500 * memory.MIB)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (state.free * memory.MIB, 6144 * memory.MIB))
    verifier = UzbekVerifier(Model(), {'[PAD]': 0})
    verifier.check = lambda samples, expected: expected
    with ExitStack() as resources:
        session = memory.SpeechMemory(verifier, resources)
        yield session, state
    assert not session.on_gpu


def test_retry_after_memory_is_available(session):
    lease, state = session
    state.free = 1900
    first = {}
    lease.before_render(first)
    assert lease.check(None, 'test') == 'test'
    state.free = 3000
    lease.check(None, 'test')
    assert first['cpuChecks'] == 2 and first['lowMemoryChecks'] == 1
    state.now = 11
    second = {}
    lease.before_render(second)
    lease.check(None, 'test')
    assert second['gpuChecks'] == 1 and lease.on_gpu
    assert 'cpuChecks' not in second
    stage = {}
    for row in (first, second):
        memory.add_render_stats(stage, row)
    assert stage['gpuChecks'] == 1 and stage['cpuChecks'] == 2
    assert stage['torchPeakMiB'] == 2500 and stage['minFreeMiB'] == 1900
    assert stage['verifierMiB'] == 1200


def test_decoder_gets_priority_and_no_immediate_reload(session):
    lease, state = session
    stats = {}
    lease.before_render(stats)
    lease.check(None, 'one')
    state.free = 390
    lease.before_render(stats)
    state.free = 3000
    lease.check(None, 'two')
    assert stats['pressureOffloads'] == 1 and not lease.on_gpu
    assert stats['gpuLoads'] == 1 and stats['cpuChecks'] == 1


def test_partial_transfer_oom_recovers(session):
    lease, state = session
    stats = {}
    lease.before_render(stats)
    lease.model.fail = True
    assert lease.check(None, 'word') == 'word'
    assert not lease.on_gpu and stats['transferOoms'] == 1
    lease.model.fail = False
    state.now = 35
    lease.check(None, 'word')
    assert lease.on_gpu


def test_verifier_oom_keeps_result_and_retries_later(session):
    lease, state = session
    stats = {}
    lease.before_render(stats)
    normal = lease.verifier.check
    lease.verifier.check = lambda x, y: (lease.model.cpu(), y)[1]
    assert lease.check(None, 'word') == 'word'
    assert stats['verificationOoms'] == 1 and stats['cpuChecks'] == 1
    lease.verifier.check = normal
    state.now = 31
    lease.check(None, 'word')
    assert stats['gpuChecks'] == 1


def test_cpu_mode_never_moves_weights(monkeypatch):
    monkeypatch.setattr(memory.settings, 'audio_device', 'cpu')
    verifier = UzbekVerifier(Model(), {'[PAD]': 0})
    verifier.check = lambda x, y: y
    with ExitStack() as resources:
        lease = memory.SpeechMemory(verifier, resources)
        stats = {}
        lease.before_render(stats)
        assert lease.check(None, 'word') == 'word'
        assert stats['cpuChecks'] == 1 and 'gpuLoads' not in stats
