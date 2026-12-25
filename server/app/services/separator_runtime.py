"""Lazy model loading. Call only inside the single background worker."""
from functools import lru_cache
from app.core.config import ROOT, settings


def device_info():
    import torch
    available = torch.cuda.is_available()
    if settings.audio_device == 'cuda' and not available:
        raise RuntimeError('CUDA requested but unavailable')
    selected = 'cuda' if available and settings.audio_device != 'cpu' else 'cpu'
    return {'device': selected, 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if available else None}


@lru_cache(maxsize=1)
def load_separator():
    import torch
    from audio_separator.separator import Separator
    info = device_info()
    model = settings.audio_separator_model
    if not model or '/' in model or '\\' in model or 'bs_roformer' not in model:
        raise ValueError('Configure an approved BS-RoFormer model filename')
    cache = (ROOT / settings.model_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    is_cuda = info['device'] == 'cuda'
    separator = Separator(model_file_dir=str(cache), use_soundfile=True,
                          use_autocast=is_cuda,
                          mdxc_params={'batch_size': 4 if is_cuda else 1,
                                       'segment_size': 256,
                                       'overlap': 2 if is_cuda else None,
                                       'override_model_segment_size': False})
    # Set the execution device before loading model weights.
    separator.torch_device = torch.device(info['device'])
    separator.load_model(model_filename=model)
    return separator
