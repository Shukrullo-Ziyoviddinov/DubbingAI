"""Offline Uzbek Wav2Vec2 CTC decoding and alignment."""
import json
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from threading import Lock

import numpy as np

from app.core.config import ROOT, settings
from app.services.pronunciation import compare_text, words


def verifier_identity() -> tuple:
    mode = settings.tts_verification or settings.navoiy_verification
    if mode == 'off':
        return ('off',)
    folder = (ROOT / (settings.tts_verifier_dir or settings.navoiy_verifier_dir)).resolve()
    files = [folder / name for name in ('config.json', 'vocab.json', 'model.safetensors')]
    if not all(path.is_file() for path in files):
        if mode == 'required':
            raise RuntimeError('Uzbek STT model missing. Run server/install_uzbek_verifier.py')
        return ('unavailable',)
    return ('local', str(folder), tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in files))


@lru_cache(maxsize=1)
def get_verifier(identity):
    if identity[0] != 'local':
        return None
    from transformers import Wav2Vec2ForCTC

    folder = Path(identity[1])
    model = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    model.eval()
    vocab = json.loads((folder / 'vocab.json').read_text(encoding='utf-8'))
    return UzbekVerifier(model, vocab)


def check_sync_audio(path, item):
    """Listen again after timing/pitch changes. Flag new omissions, without rewriting the script."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    from app.services.take_selection import selected_takes

    verified = item.get('verification') or {}
    chosen = selected_takes(verified)
    if not chosen:
        return None
    verifier = get_verifier(verifier_identity())
    if verifier is None:
        return None
    samples, sr = sf.read(path, dtype='float32')
    factor = gcd(sr, 16000)
    audio = resample_poly(samples, 16000 // factor, sr // factor)
    before = sum(c['speech']['unitErrors'] for c in chosen)
    check = verifier.check(audio, item['spokenText'])
    new_omission = (check['unitErrors'] > before and (
        check['missingWords'] or any(u['atEnd'] for u in check['omittedUnits'])
        or (check['omittedUnits'] and check['weakLetters'])))
    check['needsReview'] = bool(new_omission or check.get('letterIssues') or
                                not check['aligned'] or not check['recognized'])
    return check


def align_letters(logp: np.ndarray, ids: list[int], blank: int) -> np.ndarray | None:
    """Best CTC path, with obligatory blank between repeats. Return peak evidence per letter."""
    frames = len(logp)
    if not ids or frames < len(ids) + sum(a == b for a, b in zip(ids, ids[1:])):
        return None
    labels = np.full(len(ids) * 2 + 1, blank)
    labels[1::2] = ids
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    scores = np.full(len(labels), -np.inf, dtype=np.float32)
    scores[0] = 0
    back = np.empty((frames, len(labels)), dtype=np.int8)
    options = np.full((3, len(labels)), -np.inf, dtype=np.float32)
    for t, frame in enumerate(logp):
        options[0] = scores
        options[1, 1:] = scores[:-1]
        options[2, 2:] = scores[:-2]
        options[2, ~skip] = -np.inf
        back[t] = options.argmax(axis=0)
        scores = options.max(axis=0) + frame[labels]
    state = len(labels) - 2 + int(scores[-1] > scores[-2])
    peaks = np.full(len(ids), -np.inf)
    for t in reversed(range(frames)):
        if state % 2:
            peaks[state // 2] = max(peaks[state // 2], logp[t, labels[state]])
        state -= int(back[t, state])
    return np.exp(peaks)


class UzbekVerifier:
    def __init__(self, model, vocab):
        self.model = model
        self._inference_lock = Lock()
        self.vocab = vocab
        self.chars = {index: char for char, index in vocab.items() if len(char) == 1}
        self.blank = vocab['[PAD]']
        if self.blank != model.config.pad_token_id:
            raise ValueError('Uzbek CTC vocabulary and model disagree about blank ID')

    def accelerate_for_job(self, resources, *, release_if_needed=None):
        """Keep one FP32 verifier on the GPU only during the current job."""
        import torch

        if settings.audio_device == 'cpu' or not torch.cuda.is_available():
            return
        size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        required = size + 1536 * 2**20
        if torch.cuda.mem_get_info()[0] < required:
            if release_if_needed is None:
                return
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < required:
                release_if_needed()
            if torch.cuda.mem_get_info()[0] < required:
                return
        try:
            self.model.to('cuda')
        except torch.cuda.OutOfMemoryError:
            self.model.cpu()
            torch.cuda.empty_cache()
            return
        resources.callback(self.model.cpu)

    def check(self, mono16k: np.ndarray, expected: str) -> dict:
        import torch

        # Use a short quiet margin for the first/last consonant. Never condition the
        # independent transcription on the expected line or a language model prompt.
        samples = np.pad(mono16k, 1600)
        samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
        with self._inference_lock, torch.inference_mode():
            inputs = torch.from_numpy(samples).float()[None, :]
            try:
                logits = self.model(inputs.to(self.model.device)).logits[0]
            except torch.cuda.OutOfMemoryError:
                self.model.cpu()
                torch.cuda.empty_cache()
                logits = self.model(inputs).logits[0]
            logp = logits.float().log_softmax(-1).cpu().numpy()
        return self.compare(logp, expected)

    def compare(self, logp: np.ndarray, expected: str) -> dict:
        greedy = ''.join(self.chars.get(k, '') for k, _ in groupby(logp.argmax(axis=1)))
        script = words(expected)
        encoded = '|'.join(script)
        ids = []
        for i, char in enumerate(encoded):
            if char == "'":
                char = '‘' if i and encoded[i - 1] in 'og' else '’'
            ids.append(self.vocab[char])
        peaks = align_letters(logp, ids, self.blank)
        weak = []
        evidence = []
        if peaks is not None:
            for idx, (char, prob) in enumerate(zip(encoded, peaks)):
                if not char.isalpha():
                    continue
                # G and O alone are not evidence for the Uzbek G‘ and O‘.
                # The CTC vocabulary represents the second part separately.
                if char in 'og' and encoded[idx+1:idx+2] == "'":
                    prob = min(prob, peaks[idx+1])
                    char += "'"
                evidence.append(float(prob))
                if prob < .02:
                    word_idx = encoded.count('|', 0, idx)
                    weak.append(dict(word=script[word_idx], wordIndex=word_idx,
                                     letter=char, position=idx - encoded.rfind('|', 0, idx)))
        report = compare_text(expected, greedy.replace('|', ' '), weak_letters=weak)
        report.update(alignment=round(float(np.mean(evidence)), 4) if evidence else None,
                      weakLetters=weak, aligned=peaks is not None)
        return report

