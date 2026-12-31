"""Bounded stereo inference. Multichannel sources retain their original WAVs."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from app.services.frame_extractor import precompute_scenes
from app.services.separator_runtime import load_separator, device_info


def _read_window(audio, start, hop, margin, rate):
    left, right = max(0, start-margin), min(audio.frames, start+hop+margin)
    audio.seek(left)
    data = audio.read(right-left, dtype='float32', always_2d=True)
    # Conservative downmix preview. Original multichannel audio is preserved.
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        stereo = data[:, :2].copy()
        stereo += data[:, 2:].mean(axis=1, keepdims=True) * .5
        data = stereo / 1.5
    factor = gcd(rate, audio.samplerate)
    if rate != audio.samplerate:
        data = resample_poly(data, rate//factor, audio.samplerate//factor).astype('float32')
    begin = round((start-left)*rate/audio.samplerate)
    end = begin + round(min(hop, audio.frames-start)*rate/audio.samplerate)
    return data, begin, end


def separate(path, context):
    original = context.results['extracting_audio']['output']
    root = path.parent.parent
    target = root / 'stems'
    if target.resolve() != target or target.is_junction():
        raise ValueError('Invalid workspace')
    # Start CPU scene detection before the cold separator import. The frame
    # stage joins this job's future only when it actually needs the cuts.
    if hasattr(context, 'resources') and not hasattr(context, 'scene_future'):
        pool = context.resources.enter_context(ThreadPoolExecutor(max_workers=1))
        abort = Event()
        context.resources.callback(abort.set)
        context.scene_future = pool.submit(precompute_scenes, path, root, abort)
    start_time = perf_counter()
    separator = load_separator()
    loading = perf_counter() - start_time
    inference = 0.0
    rate = separator.sample_rate
    outputs = []
    for i, part in enumerate(original['parts']):
        source = root / 'audio' / 'original' / part['file']
        names = [f'part_{i:06d}_{name}.wav' for name in ('dialogue', 'background')]
        with sf.SoundFile(source) as audio:
            writers = [sf.SoundFile(target / name, 'w', samplerate=rate,
                                   channels=2, subtype='FLOAT') for name in names]
            try:
                # Two seconds of context on both sides avoids boundary artifacts while staying fast.
                hop = audio.samplerate * 60
                margin = audio.samplerate * 2
                # The audio handle belongs to the reader until its last future completes.
                with ThreadPoolExecutor(max_workers=1) as reader:
                    pending = reader.submit(_read_window, audio, 0, hop, margin, rate)
                    for start in range(0, audio.frames, hop):
                        context.check_stop()
                        context.report(int(100 * (i + start/audio.frames) / len(original['parts'])))
                        data, begin, end = pending.result()
                        if start + hop < audio.frames:
                            pending = reader.submit(_read_window, audio, start + hop, hop, margin, rate)
                        start_time = perf_counter()
                        stems = separator.separate_numpy(data, sample_rate=rate)
                        inference += perf_counter() - start_time
                        del data
                        for writer, key in zip(writers, ('Vocals', 'Instrumental')):
                            samples = stems[key][begin:end]
                            if not len(samples) or not np.isfinite(samples).all():
                                raise ValueError('Invalid model output')
                            writer.write(samples)
            finally:
                for writer in writers:
                    writer.close()
        outputs.append(dict(dialogue=names[0], background=names[1]))
    return dict(parts=outputs, sampleRate=rate, channels=2, device=device_info(),
                loadSeconds=round(loading, 3), inferenceSeconds=round(inference, 3),
                strategy='stereo_downmix', listeningReviewRequired=True)
