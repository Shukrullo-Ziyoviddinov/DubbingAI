"""Local finishing for a single 24 kHz mono Turbo response."""
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.ndimage import uniform_filter1d

RATE = 24000


def _clarity(x):
    # A restrained presence boost for quiet consonants. Avoid amplifying silence
    # and reduce the gain on already prominent sibilants and inhalations.
    band = sosfilt(butter(2, [1500, 4400], fs=RATE, btype='bandpass', output='sos'), x)
    power = uniform_filter1d(x*x, RATE//25)
    high = uniform_filter1d(band*band, RATE//25)
    gain = np.clip(power / (power + 1e-5), 0, 1) * np.clip(1-high/(power+1e-8), 0, 1)
    enhanced = x + .32 * gain * band
    return enhanced / max(1., np.max(abs(enhanced)) / .98)


def finish_pcm(raw, tags, perf):
    quiet = any(t in ('whispers','softly','crying','tearful','hushed','muttering','breathy')
                for t in tags)
    if not tags or len(raw) < RATE//2:
        return raw
    x = np.frombuffer(raw, dtype='<i2').astype(np.float64) / 32768
    excess = len(x) - round(perf['targetSeconds'] * RATE)
    if excess > 0:
        # Work only on near-silent 10 ms frames. Never gate quiet phonemes.
        step = RATE//100
        blocks = x[:len(x)//step*step].reshape(-1, step)
        silent = np.max(abs(blocks), axis=1) < .0008
        edges = np.flatnonzero(np.diff(np.r_[False, silent, False])).reshape(-1, 2)
        for left, right in reversed(edges):
            tail = right == len(blocks)
            if left == 0 or (not tail and perf.get('events')):
                continue
            keep = 10 if tail else 20
            cut = min(right-left-keep, excess//step)
            if cut <= 0:
                continue
            start = (left + (keep if tail else keep//2))*step
            x = np.concatenate([x[:start], x[start+cut*step:]])
            excess -= cut*step
    if quiet:
        x = _clarity(x)
    return np.rint(x * 32768).clip(-32768,32767).astype('<i2').tobytes()
