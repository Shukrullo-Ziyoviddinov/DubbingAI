"""One FP32 pronunciation verifier shared by sequential Navoiy renders in a job."""
from time import monotonic, perf_counter

from app.core.config import settings
from app.core.logging import log

MIB = 1024**2


class SpeechMemory:
    # Allow room for decoder graphs and variable-length synthesis. Use different
    # thresholds to avoid moving the verifier back and forth between two takes.
    LOAD_MARGIN = 1024 * MIB
    EVICT_MARGIN = 512 * MIB

    def __init__(self, verifier, resources):
        import torch

        self.verifier = verifier
        self.model = verifier.model
        self.cuda = torch.cuda
        self.enabled = (settings.navoiy_cuda_verifier and settings.audio_device != 'cpu'
                        and self.cuda.is_available())
        self.retry_at = 0.0
        self.reason = None if self.enabled else 'cudaDisabled'
        self.resident = False
        self.size = sum(t.numel() * t.element_size()
                        for tensors in (self.model.parameters(), self.model.buffers()) for t in tensors)
        if self.enabled:
            self.cuda.reset_peak_memory_stats()
            resources.callback(self.close)

    @property
    def on_gpu(self):
        return self.model.device.type == 'cuda'

    def close(self):
        with self.verifier._inference_lock:
            if self.on_gpu:
                self.model.cpu()
            self.cuda.empty_cache()

    def sample(self, stats):
        free, total = self.cuda.mem_get_info()
        stats['gpuTotalMiB'] = total // MIB
        stats['minFreeMiB'] = min(stats.get('minFreeMiB', total // MIB), free // MIB)
        stats['torchPeakMiB'] = self.cuda.max_memory_allocated() // MIB
        stats['verifierMiB'] = self.size // MIB
        return free

    def defer(self, stats, reason, seconds):
        self.resident = False
        self.reason = reason
        self.retry_at = monotonic() + seconds
        stats[reason] = stats.get(reason, 0) + 1
        log.info('Navoiy verifier CPU: %s, recheck in %ds', reason, seconds)

    def offload(self, stats, reason):
        with self.verifier._inference_lock:
            if not self.on_gpu:
                return False
            self.model.cpu()
        self.cuda.empty_cache()
        self.defer(stats, reason, 30)
        return True

    def before_render(self, stats):
        self.line = stats
        if not self.enabled:
            return
        if self.resident and not self.on_gpu:
            # A synchronization check may have fallen back between renders.
            self.defer(stats, 'verificationOoms', 30)
        free = self.sample(stats)
        if self.on_gpu and free < self.EVICT_MARGIN:
            self.cuda.empty_cache()
            if self.sample(stats) < self.EVICT_MARGIN:
                self.offload(stats, 'pressureOffloads')

    def place(self, stats):
        # Wait until the first real synthesis has allocated its persistent graphs.
        if not self.enabled or self.on_gpu or monotonic() < self.retry_at:
            return
        required = self.size + self.LOAD_MARGIN
        if self.sample(stats) < required:
            self.cuda.empty_cache()
            if self.sample(stats) < required:
                self.defer(stats, 'lowMemoryChecks', 10)
                return
        with self.verifier._inference_lock:
            try:
                self.model.to('cuda')
            except self.cuda.OutOfMemoryError:
                # A failed module transfer may have moved only some parameters.
                self.model.cpu()
                self.cuda.empty_cache()
                self.defer(stats, 'transferOoms', 30)
                return
        stats['gpuLoads'] = stats.get('gpuLoads', 0) + 1
        self.reason = None
        self.resident = True
        self.retry_at = 0.0
        self.sample(stats)
        log.info('Navoiy verifier CUDA, weights %d MiB', self.size // MIB)

    def check(self, samples, expected):
        stats = self.line
        self.place(stats)
        gpu = self.on_gpu
        start = perf_counter()
        report = self.verifier.check(samples, expected)
        if gpu and not self.on_gpu:
            # UzbekVerifier.check retried this same clip on CPU after CUDA OOM.
            self.defer(stats, 'verificationOoms', 30)
        device = 'gpu' if self.on_gpu else 'cpu'
        if device == 'cpu':
            stats['lastCpuReason'] = self.reason
        key = device + 'CheckSeconds'
        stats[key] = round(stats.get(key, 0) + perf_counter() - start, 4)
        key = device + 'Checks'
        stats[key] = stats.get(key, 0) + 1
        return report


def add_render_stats(stage, line):
    for key, value in line.items():
        if key == 'minFreeMiB':
            stage[key] = min(stage.get(key, value), value)
        elif key.endswith('MiB'):
            stage[key] = max(stage.get(key, 0), value)
        elif isinstance(value, str):
            stage[key] = value
        else:
            stage[key] = round(stage.get(key, 0) + value, 4)
