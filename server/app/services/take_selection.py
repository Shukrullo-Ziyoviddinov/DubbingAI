"""Rank local takes by speech evidence first, then timing, voice and delivery."""
import math

import numpy as np

from app.services.speaker_detection import _extract_speaker_embedding


def selected_takes(verification):
    return [candidate for span in verification.get('spans', [])
            for candidate in span['candidates'] if candidate['seed'] == span['selectedSeed']]


def speech_summary(item):
    """Expose the selected readings without returning details of all rejected takes."""
    verification = item.get('verification') or {}
    if not verification:
        return None
    chosen = selected_takes(verification)
    return dict(mode=verification['mode'], needsReview=verification['needsReview'],
                takes=sum(len(span['candidates']) for span in verification['spans']),
                expected=' '.join(c['speech']['expected'] for c in chosen),
                recognized=' '.join(c['speech']['recognized'] for c in chosen),
                missingWords=[w for c in chosen for w in c['speech']['missingWords']],
                weakLetters=[w for c in chosen for w in c['speech']['weakLetters']],
                omittedUnits=[w for c in chosen for w in c['speech']['omittedUnits']],
                differences=[d for c in chosen for d in c['speech']['differences']])


def worse_replacement(previous, new):
    """Protect a selected reading against a less complete automatic repair."""
    before = selected_takes(previous.get('verification') or {})
    after = selected_takes(new.get('verification') or {})
    if not before:
        return False
    if not after:
        return True
    return (sum(c['speech']['unitErrors'] for c in after) > sum(c['speech']['unitErrors'] for c in before)
            or sum(c['score'] for c in after) / len(after) < sum(c['score'] for c in before) / len(before))


def delivery_features(samples: np.ndarray) -> dict:
    """Relative pitch and energy ranges in 16 kHz mono, independent of voice register."""
    if len(samples) < 8000:
        return {}
    import librosa

    rms = librosa.feature.rms(y=samples, frame_length=1024, hop_length=256)[0]
    active = rms > max(.001, np.percentile(rms, 90) * .15)
    if active.sum() < 12:
        return {}
    f0 = librosa.yin(samples, fmin=65, fmax=430, sr=16000, frame_length=1024, hop_length=256)
    voiced = f0[active & np.isfinite(f0) & (f0 > 67) & (f0 < 425)]
    low, high = np.percentile(rms[active], [10, 90])
    features = {'energyRangeDb': round(20 * math.log10(high / low), 2)}
    if len(voiced) >= 12:
        low, high = np.percentile(voiced, [15, 85])
        features['pitchRangeSt'] = round(12 * math.log2(high / low), 2)
        n = max(3, len(voiced) // 4)
        features['pitchChangeSt'] = round(12 * math.log2(np.median(voiced[-n:]) / np.median(voiced[:n])), 2)
    return features


def assess_take(samples, verifier, expected, ref_embedding, target, source, issues):
    report = verifier.check(samples, expected)
    features = delivery_features(samples)
    duration = len(samples) / 16000
    similarity = None
    if ref_embedding is not None:
        embedding = _extract_speaker_embedding(samples)
        if embedding is not None:
            similarity = round(float(np.dot(embedding, ref_embedding)), 4)
    # Pitch/energy are only tie breakers. Never sacrifice a clear word for expressivity.
    penalty = 0.0
    if target:
        ratio = duration / target
        penalty += min(12, 25 * max(0, ratio - 1.07) + 3 * max(0, .72 - ratio))
    if similarity is not None:
        penalty += 5 * max(0, .8 - similarity)
    for key, scale in [('pitchRangeSt', 5), ('energyRangeDb', 6), ('pitchChangeSt', 6)]:
        if key in features and key in source:
            penalty += min(1.5, abs(source[key] - features[key]) / scale)
    count = report['unitCount']
    errors = report['unitErrors']
    uncertain = count < 4
    mismatch = min(1.0, report['errorRate'])
    penalty += (22 if uncertain else 75) * mismatch
    penalty += min(12, errors * 1.5)
    penalty += min(8, len(report['omittedUnits']) * 2)
    # A missing syllable can have a tiny average error rate in a long sentence.
    # Penalize it more when independent decoding and alignment agree on the word.
    weak_words = {letter['word'] for letter in report['weakLetters']}
    supported = [u for u in report['omittedUnits'] if u['word'] in weak_words]
    penalty += min(18, 7 * len(supported)) + min(18, 9 * len(report['missingWords']))
    penalty += 14 * (1 - (report['alignment'] or 0))
    penalty += 35 * len(issues)
    if not report['recognized'] and count >= 4:
        penalty += 35
    significant = (not report['aligned'] or not report['recognized']
                   or bool(report['missingWords'] or report['extraWords'])
                   or any(u['atEnd'] for u in report['omittedUnits'])
                   or bool(supported)
                   or (errors > 0 and count <= 8 and bool(report['weakLetters']))
                   or (errors >= 2 and mismatch > .12) or mismatch > .25)
    return dict(score=round(100 - penalty, 3), durationSeconds=round(duration, 4),
                voiceSimilarity=similarity, delivery=features, speech=report,
                audioWarnings=issues, needsReview=significant, shortUtterance=uncertain)

