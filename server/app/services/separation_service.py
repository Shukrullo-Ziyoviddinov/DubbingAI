"""Bounded stereo inference. Multichannel sources retain their original WAVs."""
import threading
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from app.services.frame_extractor import precompute_scenes
from app.services.separator_runtime import load_separator, device_info


def separate(path, context):
    separator = load_separator()
    rate = separator.sample_rate
    original = context.results['extracting_audio']['output']
    root = path.parent.parent
    target = root / 'stems'
    if target.resolve() != target or target.is_junction():
        raise ValueError('Invalid workspace')
    scene_thread = threading.Thread(target=precompute_scenes, args=(path, root), daemon=True)
    scene_thread.start()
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
                for start in range(0, audio.frames, hop):
                    context.check_stop()
                    context.report(int(100 * (i + start/audio.frames) / len(original['parts'])))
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
                    data = resample_poly(data, rate//factor, audio.samplerate//factor).astype('float32')
                    stems = separator.separate_numpy(data, sample_rate=rate)
                    begin = round((start-left)*rate/audio.samplerate)
                    end = begin + round(min(hop, audio.frames-start)*rate/audio.samplerate)
                    for writer, key in zip(writers, ('Vocals', 'Instrumental')):
                        samples = stems[key][begin:end]
                        if not len(samples) or not np.isfinite(samples).all():
                            raise ValueError('Invalid model output')
                        writer.write(samples)
            finally:
                for writer in writers:
                    writer.close()
        outputs.append(dict(dialogue=names[0], background=names[1]))
    scene_thread.join(timeout=30)
    return dict(parts=outputs, sampleRate=rate, channels=2, device=device_info(),
                strategy='stereo_downmix', listeningReviewRequired=True)
