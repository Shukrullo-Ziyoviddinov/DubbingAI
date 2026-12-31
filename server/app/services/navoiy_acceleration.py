"""CosyVoice2 inference optimizations confined to the loaded Navoiy instance."""
from functools import lru_cache, partial
import logging
from threading import Lock

log = logging.getLogger(__name__)


def _ras(scores, decoded_tokens, sampling, top_p=.8, top_k=25, win_size=10, tau_r=.1):
    """CosyVoice RAS with one prefix transfer instead of per-candidate GPU waits."""
    import numpy as np

    values, ids = scores.softmax(dim=0).sort(descending=True, stable=True)
    prefix = values[:top_k].float().cpu().numpy().cumsum()
    count = min(len(prefix), 1 + int(prefix.searchsorted(np.float32(top_p))))
    token = ids[values[:count].multinomial(1, replacement=True)].item()
    if decoded_tokens[-win_size:].count(token) >= win_size * tau_r:
        scores[token] = -float('inf')
        token = scores.softmax(dim=0).multinomial(1, replacement=True).item()
    return token


def cache_reference(frontend):
    # Navoiy already reuses the same immutable 16 kHz reference tensor. Do not
    # cache the text or instruction. CosyVoice modifies length tensors in place.
    def cached(extract):
        reuse = lru_cache(maxsize=16)(extract)

        def get(wav):
            if not hasattr(wav, 'device'):
                return extract(wav)
            value = reuse(wav)
            if isinstance(value, tuple):
                return value[0], value[1].clone()
            return value
        return get

    for name in ('_extract_speech_feat', '_extract_speech_token', '_extract_spk_embedding'):
        if hasattr(frontend, name):
            setattr(frontend, name, cached(getattr(frontend, name)))


class _DecodeGraph:
    """Capture the single-token Qwen backbone. Keep sampling and the vocoder unchanged."""
    capacity = 1024

    def __init__(self, backbone, example):
        import torch
        from transformers import StaticCache

        self.backbone = backbone
        self.cache = StaticCache(config=backbone.config, max_batch_size=1, max_cache_len=self.capacity,
                                 device=example.device, dtype=torch.get_autocast_dtype('cuda'))
        self.position = torch.zeros(1, device=example.device, dtype=torch.long)
        self.input = torch.zeros_like(example[:, :1].contiguous())
        stream = torch.cuda.current_stream()
        if stream == torch.cuda.default_stream():
            raise RuntimeError('CosyVoice decoder needs a dedicated CUDA stream')
        for _ in range(2):
            self.forward(self.input, self.position)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode='thread_local'):
            self.output = self.forward(self.input, self.position)

    def forward(self, inputs, positions):
        # CosyVoice consumes the final hidden state, not the 151k text vocabulary logits.
        return self.backbone(inputs_embeds=inputs, cache_position=positions,
                             past_key_values=self.cache, use_cache=True,
                             output_hidden_states=False, return_dict=True).last_hidden_state

    def generate(self, lm, inputs, sampling, minimum, maximum):
        import torch

        self.cache.reset()
        length = inputs.shape[1]
        hidden = self.forward(inputs, torch.arange(length, device=inputs.device))
        tokens = []
        for i in range(maximum):
            if i:
                self.input.copy_(lm.speech_embedding.weight[tokens[-1]].view(1, 1, -1))
                self.position.fill_(length+i-1)
                self.graph.replay()
                hidden = self.output
            scores = lm.llm_decoder(hidden[:, -1]).log_softmax(dim=-1).squeeze(0)
            token = lm.sampling_ids(scores, tokens, sampling, ignore_eos=i < minimum)
            if token in lm.stop_token_ids:
                break
            tokens.append(token)
        return tokens


def enable_decode_graph(lm):
    """Use the normal decoder for unsupported models, devices and long inputs."""
    if type(lm).__name__ != 'Qwen2LM' or hasattr(lm, 'vllm'):
        return
    import torch
    # These linear projections already execute in FP16 under CosyVoice autocast.
    # Avoid replaying conversion of every weight on every generated token.
    for layer in lm.llm.model.model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.half()
    sampler = lm.sampling
    if (isinstance(sampler, partial) and not sampler.args
            and sampler.func.__module__ == 'cosyvoice.utils.common'
            and sampler.func.__name__ == 'ras_sampling'):
        lm.sampling = partial(_ras, **sampler.keywords)
    original = lm.inference_wrapper
    graph = None
    disabled = False
    lock = Lock()

    def decode(lm_input, sampling, min_len, max_len, uuid):
        nonlocal graph, disabled
        import torch
        if (disabled or not lm_input.is_cuda or lm_input.shape[0] != 1
                or lm_input.shape[1] + max_len > _DecodeGraph.capacity):
            yield from original(lm_input, sampling, min_len, max_len, uuid)
            return
        with lock:
            rng = torch.cuda.get_rng_state(lm_input.device)
            try:
                if graph is None:
                    graph = _DecodeGraph(lm.llm.model.model, lm_input)
                tokens = graph.generate(lm, lm_input, sampling, min_len, max_len)
            except (RuntimeError, ValueError, TypeError, AttributeError, ImportError) as exc:
                disabled = True
                graph = None
                torch.cuda.set_rng_state(rng, lm_input.device)
                log.warning('Navoiy CUDA graph unavailable, using standard decoder: %s', exc)
                yield from original(lm_input, sampling, min_len, max_len, uuid)
                return
        yield from tokens

    lm.inference_wrapper = decode


def enable_flow_graph(decoder):
    """Capture the repeated non-streaming CosyVoice estimator for one utterance."""
    from threading import local
    from types import FunctionType, MethodType
    import torch

    estimator = getattr(decoder, 'estimator', None)
    if type(estimator).__name__ != 'CausalConditionalDecoder':
        return
    forward = getattr(estimator.forward, '__func__', None)
    if forward is None or not hasattr(decoder, 'forward_estimator'):
        return
    original_mask = forward.__globals__.get('add_optional_chunk_mask')
    if original_mask is None:
        return

    def mask(xs, masks, dynamic, left, chunk, static, context):
        if dynamic or static or chunk:
            return original_mask(xs, masks, dynamic, left, chunk, static, context)
        # CosyVoice replaces entirely padded rows with True. Stay on device
        # instead of calling .item() in every attention block.
        return masks | ~masks.any(dim=-1, keepdim=True)

    # Bind to this instance only. Leave the imported module and CPU path intact.
    fn = FunctionType(forward.__code__, dict(forward.__globals__, add_optional_chunk_mask=mask),
                      forward.__name__, forward.__defaults__, forward.__closure__)
    estimator.forward = MethodType(fn, estimator)
    estimate = decoder.forward_estimator
    state = local()

    def run(x, mask, mu, t, spks, cond, streaming=False):
        args = (x, mask, mu, t, spks, cond)
        if streaming or not x.is_cuda or getattr(state, 'disabled', False):
            return estimate(*args, streaming=streaming)
        # solve_euler reuses the six buffers in place for every step.
        if not hasattr(state, 'args') or any(a is not b for a, b in zip(state.args, args)):
            state.args = args
            state.graph = state.output = None
            return estimate(*args, streaming=False)
        try:
            if state.graph is None:
                graph = torch.cuda.CUDAGraph()
                # A fresh stream per take leaves a separate cuBLAS workspace
                # allocated for each capture. Reuse the worker's capture stream.
                if getattr(state, 'device', None) != x.device:
                    state.stream = torch.cuda.Stream(device=x.device)
                    state.device = x.device
                stream = state.stream
                stream.wait_stream(torch.cuda.current_stream(x.device))
                with torch.cuda.stream(stream):
                    graph.capture_begin(capture_error_mode='thread_local')
                    try:
                        state.output = estimate(*args, streaming=False)
                    finally:
                        graph.capture_end()
                state.graph = graph
            state.graph.replay()
            return state.output
        except (RuntimeError, TypeError, AttributeError) as exc:
            state.disabled = True
            state.graph = state.output = state.args = None
            log.warning('Navoiy flow graph unavailable: %s', exc)
            return estimate(*args, streaming=False)

    decoder.forward_estimator = run
