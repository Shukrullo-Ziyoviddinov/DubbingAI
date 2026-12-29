"""Rank speech takes by speech evidence first, then timing, voice and delivery."""
import math
import re
from pathlib import Path

import soundfile as sf
from app.services.uzbek_dialogue import TAG

import numpy as np

from app.services.pronunciation import compare_text
from app.services.speaker_detection import _extract_speaker_embedding


def selected_takes(verification):
    chosen = []
    for span in verification.get('spans', []):
        if 'selectedIndex' in span:
            chosen.append(span['candidates'][span['selectedIndex']])
        else:
            # Legacy jobs only used a different seed for each reading.
            chosen.extend(c for c in span['candidates'] if c['seed'] == span['selectedSeed'])
    return chosen


def letter_issues(report):
    """Re-evaluate older cached transcriptions without changing the saved audio."""
    if 'letterIssues' in report:
        return report['letterIssues']
    if report.get('expected') and 'recognized' in report:
        return compare_text(report['expected'], report['recognized'])['letterIssues']
    return []


def speech_summary(item):
    """Expose the selected readings without returning details of all rejected takes."""
    verification = item.get('verification') or {}
    if not verification:
        return None
    chosen = selected_takes(verification)
    issues = [w for c in chosen for w in letter_issues(c['speech'])]
    return dict(mode=verification['mode'], needsReview=verification['needsReview'] or bool(issues),
                takes=sum(len(span['candidates']) for span in verification['spans']),
                expected=' '.join(c['speech']['expected'] for c in chosen),
                recognized=' '.join(c['speech']['recognized'] for c in chosen),
                missingWords=[w for c in chosen for w in c['speech']['missingWords']],
                weakLetters=[w for c in chosen for w in c['speech']['weakLetters']],
                letterIssues=issues,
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
    return (sum(len(letter_issues(c['speech'])) for c in after)
            > sum(len(letter_issues(c['speech'])) for c in before)
            or sum(c['speech']['unitErrors'] for c in after) > sum(c['speech']['unitErrors'] for c in before)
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
    # A single Q/K or G‘/G substitution in a long line must not disappear
    # into its average error rate or be outweighed by a better timing fit.
    letters = report.get('letterIssues', [])
    penalty += min(36, sum(12 if err['unit'] in ("g'", 'q', 'r') else 6 for err in letters))
    # A missing syllable can have a tiny average error rate in a long sentence.
    # Penalize it more when independent decoding and alignment agree on the word.
    weak_words = {letter['word'] for letter in report['weakLetters']}
    supported = [u for u in report['omittedUnits'] if u['word'] in weak_words]
    penalty += min(18, 7 * len(supported)) + min(18, 9 * len(report['missingWords']))
    penalty += 14 * (1 - (report['alignment'] or 0))
    penalty += 35 * len(issues)
    if not report['recognized'] and count >= 4:
        penalty += 35
    significant = (not report['aligned'] or not report['recognized'] or bool(letters)
                   or bool(report['missingWords'] or report['extraWords'])
                   or any(u['atEnd'] for u in report['omittedUnits'])
                   or bool(supported)
                   or (errors > 0 and count <= 8 and bool(report['weakLetters']))
                   or (errors >= 2 and mismatch > .12) or mismatch > .25)
    return dict(score=round(100 - penalty, 3), durationSeconds=round(duration, 4),
                voiceSimilarity=similarity, delivery=features, speech=report,
                audioWarnings=issues, needsReview=significant, shortUtterance=uncertain)


def take_rank(candidate):
    """Prefer a complete, usable reading before comparing delivery scores."""
    usable = not candidate['audioWarnings'] and not candidate['needsReview']
    return usable, candidate['score']



def dialogue_stem_files(root: Path) -> list[tuple[Path, float, float]]:
    stems_dir = root / 'stems'
    if not stems_dir.is_dir():
        return []
    paths = sorted(stems_dir.glob('part_*_dialogue.wav'))
    if not paths:
        single = stems_dir / 'vocals.wav'
        if single.is_file():
            paths = [single]
    indexed: list[tuple[Path, float, float]] = []
    offset = 0.0
    for p in paths:
        dur = float(sf.info(str(p)).duration)
        indexed.append((p, offset, dur))
        offset += dur
    return indexed


def check_take(samples: np.ndarray, text: str, sr: int) -> tuple[np.ndarray, list[str]]:
    """Catch silence, implausibly fast speech and long unmarked dropouts before stretching."""
    if not len(samples) or not np.isfinite(samples).all():
        return samples, ['invalid_audio']
    step = max(1, sr // 100)
    blocks = np.pad(samples, (0, -len(samples) % step)).reshape(-1, step)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    active = np.flatnonzero(rms > max(0.0005, float(rms.max()) * 0.008))
    if not len(active):
        return samples, ['silent_audio']
    # Retain quiet consonants, inhalations and the tail of the final syllable.
    left = max(0, (int(active[0]) - 6) * step)
    right = (int(active[-1]) + 1 + 10) * step
    samples = samples[left:right]
    issues = []
    if len(rms) > 2 and min(rms[-2:]) > max(0.025, float(rms.max()) * 0.2):
        issues.append('abrupt_ending')
    words = TAG.sub('', text)
    syllables = len(re.findall(r'[aeiou]', words, re.I))
    if len(samples) / sr < max(0.15, syllables / 9.5):
        issues.append('speech_too_short')
    if len(samples) / sr > max(2.5, syllables * 0.55 + 1.5):
        issues.append('speech_too_long')
    if len(active) > 1 and np.max(np.diff(active)) > 90 and not re.search(r'\.\.\.|…|\[breath\]|\[laughter\]', text):
        issues.append('long_internal_gap')
    return samples, issues


def select_wav(render, expected, identity, target, source, limit):
    """Rank independent whole-line WAVs. A provider only supplies render(attempt)."""
    import io
    from scipy.signal import resample_poly
    from app.services.speech_verification import get_verifier

    verifier = get_verifier(identity)
    best = None
    candidates = []
    for attempt in range(limit):
        wav, meta = render(attempt)
        samples, rate = sf.read(io.BytesIO(wav), dtype='float32')
        if samples.ndim != 1:
            raise ValueError('Expected mono TTS audio')
        _, warnings = check_take(samples, expected, rate)
        if 'invalid_audio' in warnings or 'silent_audio' in warnings:
            candidates.append(dict(attempt=attempt, audioWarnings=warnings))
            continue
        if verifier:
            divisor = math.gcd(rate, 16000)
            mono = resample_poly(samples, 16000 // divisor, rate // divisor)
            score = assess_take(mono, verifier, expected, None, target, source, warnings)
        else:
            score = dict(score=-len(warnings), needsReview=False, audioWarnings=warnings)
        score['attempt'] = attempt
        candidates.append(score)
        if best is None or take_rank(score) > take_rank(best[2]):
            best = wav, meta, score
        if not warnings and not score['needsReview']:
            break
    if best is None:
        raise ValueError('No audible TTS take')
    wav, meta, winner = best
    spans = []
    if verifier:
        spans.append(dict(selectedIndex=winner['attempt'], candidates=candidates,
                          needsReview=winner['needsReview'], sourceDelivery=source))
    meta.update(spokenText=expected, retries=len(candidates)-1, audioWarnings=winner['audioWarnings'],
                verification=dict(mode=identity[0], spans=spans, needsReview=winner['needsReview']))
    return wav, meta
