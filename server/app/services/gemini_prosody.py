"""Local performance cues for Gemini. Never send adjacent dialogue or source audio."""
import re

import numpy as np
from scipy.signal import find_peaks

from app.services.uzbek_dialogue import annotated_dialogue, canonical, plain_dialogue


def _pitch(frames):
    """Estimate periodicity in voiced 50 ms windows. Reject weak or noisy peaks."""
    x = frames - frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(x, n=2048)) ** 2)[:, :231]
    lag = ac[:, 37:230].argmax(axis=1) + 37
    rows = np.arange(len(x))
    strong = (ac[rows, lag] > .42 * ac[:, 0]) & (lag > 37) & (lag < 229)
    return np.where(strong, 16000 / lag, np.nan)


def contour(audio):
    """Relative energy, pitch and syllable-like peaks, measured on isolated 16 kHz speech."""
    if audio is None or len(audio) < 8000 or not np.isfinite(audio).all():
        return {}
    frames = np.lib.stride_tricks.sliding_window_view(audio, 800)[::320]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    level = np.percentile(rms, 90)
    if level < .002:
        return {}
    active = rms > max(.001, level * .11)
    indices = np.flatnonzero(active)
    if len(indices) < 15:
        return {}
    result = {}
    gaps = [(round(i*.02+.05, 3), round(j*.02, 3))
            for i, j in zip(indices, indices[1:]) if j-i >= 12]
    if gaps:
        result['gaps'] = gaps
    hz = _pitch(frames[indices])
    db = 20*np.log10(rms[indices])
    sections = np.array_split(np.arange(len(indices)), 3)
    levels = [float(np.median(db[s])) for s in sections]
    rise = levels[-1] - levels[0]
    if abs(rise) >= 4:
        result['volume'] = 'building in volume' if rise > 0 else 'softening towards the end'
    elif levels[1] > max(levels[0], levels[2]) + 4:
        result['volume'] = 'swell in the middle then ease back'
    first, last = hz[sections[0]], hz[sections[-1]]
    if min(np.isfinite(first).sum(), np.isfinite(last).sum()) >= 4:
        shift = 12*np.log2(np.nanmedian(last) / np.nanmedian(first))
        if 2.5 <= abs(shift) <= 11:
            result['pitch'] = 'rising pitch' if shift > 0 else 'falling pitch'
    envelope = np.convolve(rms, np.ones(5)/5, mode='same')
    peaks, _ = find_peaks(envelope, distance=6, prominence=level*.18)
    if len(peaks) >= 4:
        counts = np.histogram(peaks, bins=2, range=(indices[0], indices[-1]+1))[0]
        if min(counts) and abs(int(counts[1])-int(counts[0])) >= 2:
            result['rhythm'] = 'accelerating' if counts[1] > counts[0] else 'slowing down'
    peak = int(np.argmax(envelope))
    if envelope[peak] > 1.85*np.median(rms[indices]) and len(peaks) >= 2:
        result['accent'] = round((peak*.02+.025)*16000 / len(audio), 3)
    return result


def _events(segment, perf, gaps):
    """Anchor existing events to nearby quiet intervals, without inventing breaths."""
    start, end = segment['start'], segment['end']
    intervals = [(start+a, min(end, start+b)) for a, b in gaps if start+b < end]
    events = []
    for event in perf.get('events') or []:
        if event['end'] <= start or event['start'] >= end:
            continue
        if intervals and event['kind'] in ('pause', 'breath'):
            middle = (event['start'] + event['end']) / 2
            a, b = min(intervals, key=lambda gap: abs(sum(gap)/2-middle))
            if abs((a+b)/2-middle) <= .25:
                event = dict(event, start=a, end=b)
        events.append(event)
    for a, b in intervals:
        if b-a >= .30 and not any(e['start'] < b+.15 and e['end'] > a-.15 for e in events):
            events.append(dict(kind='pause', start=a, end=b))
    return events


def _scene(segment, previous, following):
    text = segment['text'].strip()
    ids = segment.get('speakerIds') or []
    if previous and -.15 <= segment['start'] - previous['end'] <= 1.5:
        prior = previous['text'].strip()
        if (prior.endswith(('?', '?!', '!?')) and not text.endswith('?')
                and (not ids or previous.get('speakerIds') != ids or len(text.split()) <= 3)):
            return 'direct reply' if len(text.split()) <= 5 else 'answering conversationally'
        if prior.endswith(('…', '...', '—', ',')) and ids and previous.get('speakerIds') == ids:
            return 'continue the thought without restarting'
    if following and -.15 <= following['start'] - segment['end'] < .9:
        if text.endswith(('—', '…', '...')):
            return 'break off mid-thought'
        if following['start'] < segment['end'] and ids != following.get('speakerIds'):
            return 'finish abruptly as interrupted'
        if text.endswith('?') and not following['text'].rstrip().endswith('?'):
            return 'question expecting a reply'
        if ids and following.get('speakerIds') == ids and text.endswith((',', ':')):
            return 'leave the thought open'
    return ''


def direct(segment, perf, clip, previous=None, following=None):
    """Return a new performance map. Raw audio and neighbor text stay local."""
    measurable = not (segment.get('uncertain') or len(segment.get('speakerIds') or []) > 1
                      or (previous and previous['end'] > segment['start'] + .15)
                      or (following and following['start'] < segment['end'] - .15))
    shape = contour(clip) if measurable else {}
    result = dict(perf, contour=shape, sceneCue=_scene(segment, previous, following))
    result['events'] = _events(segment, perf, shape.get('gaps', []))
    marked = annotated_dialogue(segment['text'], segment.get('annotatedText', ''))
    for m in re.finditer(r'\[(breath|laughter)\]', marked):
        kind = 'breath' if m[1] == 'breath' else 'laugh'
        if any(e['kind'] == kind for e in result['events']):
            continue
        ratio = len(plain_dialogue(marked[:m.start()])) / max(1, len(segment['text']))
        pos = segment['start'] + (segment['end']-segment['start'])*ratio
        result['events'].append(dict(kind=kind, start=max(segment['start'], pos-.08),
                                     end=min(segment['end'], pos+.16)))
    return result


def clarity(text, segment, perf):
    """Estimate articulation load on the spoken version, after lexicon expansion."""
    duration = max(.1, segment.get('end', 0) - segment.get('start', 0))
    syllables = len(re.findall('[aeiou]', text, re.I))
    words = re.findall(r"[^\W\d_]+(?:['‘’ʻʼ][^\W\d_]+)*", text)
    dense = syllables >= 16 and (syllables / duration > 6 or
                                (syllables >= 25 and perf.get('speed') == 'fast'))
    hard = any((len(w) >= 6 and w.istitle() and (i or len(w) >= 8)) or
               re.search(r"g'|q.*[qr]|[qr].*q|r[nt][a-z]*$", canonical(w))
               for i, w in enumerate(words))
    return dense, hard


def emphasis(text, perf):
    """Use one grounded stress cue. Preserve names, spelling, and the saved script."""
    if perf.get('uncertain') or 'whispering' in perf.get('delivery', []):
        return text
    words = list(re.finditer(r"[^\W\d_]+(?:['‘’ʻʼ][^\W\d_]+)*", text))
    if len(words) < 3:
        return text
    accent = perf.get('contour', {}).get('accent')
    choices = []
    for index, m in enumerate(words):
        word = canonical(m[0])
        if len(word) < 3 or word in ('bilan', 'uchun', 'ham', 'edi', 'esa', 'deb', 'lekin', 'ammo',
                                    'kabi', 'qilishi', 'kerak', "bo'lib", 'yoki', "ya'ni"):
            continue
        if m[0][0].isupper() and (index or words[1][0][0].isupper() or len(word) >= 8):
            continue
        strong = word in ('faqat', 'hech', 'aslo', 'aynan', 'mutlaqo', 'emas', "yo'q", 'albatta')
        distance = abs((m.start()+m.end())/2 / len(text) - accent) if accent is not None else 1
        if distance <= .15 or (strong and perf.get('intensity') == 'high'):
            choices.append((distance - .16*strong, index))
    if not choices:
        return text
    match = words[min(choices)[1]]
    return text[:match.start()] + match[0].upper() + text[match.end():]


def speech_boundaries(text):
    """Map timing to approximate spoken syllables. Keep names and repeated words together."""
    words = list(re.finditer(r'\S+', text))
    weights = [max(1, len(re.findall('[aeiou]', w[0], re.I))) for w in words]
    total = sum(weights)
    points = {0: 0., len(text): 1.}
    elapsed = 0
    for i, (left, right) in enumerate(zip(words, words[1:])):
        elapsed += weights[i]
        if canonical(right[0].strip(',.!?')) in ('kabi', 'ham', 'uchun', 'bilan', 'edi', 'ekan'):
            continue
        if left[0][-1].isalpha() and left[0][0].isupper() and right[0][0].isupper():
            continue
        if left[0][-1] not in '…—' and canonical(left[0].rstrip(',.-')) == canonical(right[0].rstrip(',.-')):
            continue
        points[left.end()] = elapsed / total
    return points
