"""Lazy Navoiy TTS (CosyVoice2 + aisha-org/navoiy-tts) runtime loader."""
from functools import lru_cache
from pathlib import Path
import sys

from app.core.config import ROOT, settings


def device_info() -> dict:
    import torch

    available = torch.cuda.is_available()
    if settings.audio_device == 'cuda' and not available:
        raise RuntimeError('CUDA requested but unavailable for Navoiy TTS')
    selected = 'cuda' if available and settings.audio_device != 'cpu' else 'cpu'
    return {
        'device': selected,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if available else None,
    }


def _ensure_cosyvoice_paths(cosyvoice_dir: Path, model_dir: Path) -> None:
    for candidate in (model_dir, cosyvoice_dir, cosyvoice_dir / 'third_party' / 'Matcha-TTS'):
        text = str(candidate)
        if candidate.is_dir() and text not in sys.path:
            sys.path.insert(0, text)


def _unwrap_state_dict(value):
    if not isinstance(value, dict):
        return value
    for key in ('state_dict', 'model', 'llm'):
        nested = value.get(key)
        if isinstance(nested, dict):
            return _unwrap_state_dict(nested)
    return value


@lru_cache(maxsize=1)
def load_navoiy_tts():
    """Load CosyVoice2-0.5B with Navoiy TTS LLM weights once per worker process."""
    import torch

    info = device_info()
    model_dir = (ROOT / settings.navoiy_model_dir).resolve()
    base_model_dir = (ROOT / settings.navoiy_base_model_dir).resolve()
    cosyvoice_dir = (ROOT / settings.navoiy_cosyvoice_dir).resolve()

    if not model_dir.is_dir():
        raise RuntimeError(
            f'Navoiy TTS model directory not found: {model_dir}. '
            'Download aisha-org/navoiy-tts into ai_models/navoiy-tts first.'
        )
    if not base_model_dir.is_dir():
        raise RuntimeError(
            f'CosyVoice2-0.5B base model directory not found: {base_model_dir}. '
            'Download FunAudioLLM/CosyVoice2-0.5B into ai_models/CosyVoice2-0.5B first.'
        )
    if not cosyvoice_dir.is_dir():
        raise RuntimeError(
            f'CosyVoice repository directory not found: {cosyvoice_dir}. '
            'Clone FunAudioLLM/CosyVoice into ai_models/CosyVoice first.'
        )

    _ensure_cosyvoice_paths(cosyvoice_dir, model_dir)
    try:
        import soundfile as sf
        import torchaudio
        import cosyvoice.utils.file_utils as cv_file_utils
        import cosyvoice.cli.frontend as cv_frontend
        from cosyvoice.cli.cosyvoice import CosyVoice2
    except Exception as exc:  # pragma: no cover - depends on external repo
        raise RuntimeError(f'Failed to import CosyVoice2 from {cosyvoice_dir}: {exc}') from exc

    def _soundfile_load_wav(wav, target_sr, min_sr=16000):
        if isinstance(wav, torch.Tensor):
            speech = wav.float()
            if speech.ndim == 1:
                speech = speech.unsqueeze(0)
            sample_rate = 16000
        else:
            data, sample_rate = sf.read(str(wav), dtype='float32', always_2d=True)
            speech = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
        if sample_rate != target_sr:
            assert sample_rate >= min_sr, f'wav sample rate {sample_rate} must be >= {min_sr}'
            speech = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)(speech)
        return speech

    # torchaudio 2.11+ requires torchcodec for torchaudio.load; use soundfile instead.
    cv_file_utils.load_wav = _soundfile_load_wav
    cv_frontend.load_wav = _soundfile_load_wav

    use_fp16 = info['device'] == 'cuda'
    model = CosyVoice2(str(base_model_dir), load_jit=False, load_trt=False, fp16=use_fp16)

    joint_ckpt = model_dir / 'emotion_600h_joint.pt'
    if not joint_ckpt.is_file():
        raise RuntimeError(f'Missing Uzbek Navoiy TTS checkpoint: {joint_ckpt}')
    state = _unwrap_state_dict(torch.load(str(joint_ckpt), map_location='cpu', weights_only=True))
    llm = model.model.llm
    incompatible = llm.load_state_dict(state, strict=False)
    if set(incompatible.missing_keys).intersection(dict(llm.named_parameters())):
        raise RuntimeError('Incomplete Navoiy TTS weights for this CosyVoice2 model')
    llm.eval()
    from app.services.navoiy_acceleration import cache_reference, enable_decode_graph, enable_flow_graph
    cache_reference(model.frontend)
    if use_fp16 and settings.navoiy_cuda_graph:
        enable_decode_graph(llm)
        if settings.navoiy_flow_graph:
            enable_flow_graph(getattr(model.model.flow, "decoder", None))

    return model
