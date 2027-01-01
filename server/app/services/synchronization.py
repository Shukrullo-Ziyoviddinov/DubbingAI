"""Audio synchronization: duration matching, pitch-preserving tempo, shortening, and timeline assembly."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.services.gemini_client import AIError, response_schema
from app.services.retry_cache import fingerprint, read_records, reject, rejected_takes
from app.schemas.translation import duration_advisory
from app.services.tts import SAFE_ID, prepare_take, update_take
from app.services.uzbek_dialogue import (
    DIALOGUE_DIRECTION, edit_dialogue, speech_deadline, timing_annotation, timing_edit_allowed,
)

TARGET_SAMPLE_RATE = 24000
MAX_NATURAL_TEMPO = 1.10
SAME_SPEAKER_GAP = 0.06
BREATH_PAUSE_GAP = 0.14


class Synchronization(Protocol):
    def align_speech(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...


class CondensedLine(BaseModel):
    model_config = ConfigDict(extra='forbid')
    segmentId: str
    shortText: str = Field(min_length=1, max_length=10000)
    note: str = Field(max_length=500)


def _atempo_chain(tempo: float) -> str:
    factors = []
    remaining = tempo
    while remaining > 2.0:
        factors.append('atempo=2.0')
        remaining /= 2.0
    while remaining < 0.5:
        factors.append('atempo=0.5')
        remaining /= 0.5
    factors.append(f'atempo={remaining:.6f}')
    return ','.join(factors)


def _dialogue_files(root: Path, context) -> list[tuple[Path, float, float]]:
    results = getattr(context, 'results', None) or {}
    parts = ((results.get('separating_dialogue') or {}).get('output') or {}).get('parts') or []
    files = []
    offset = 0.0
    for part in parts:
        fpath = (root / 'stems' / part['dialogue']).resolve()
        if fpath.is_relative_to((root / 'stems').resolve()) and fpath.is_file():
            dur = float(sf.info(fpath).duration)
            files.append((fpath, offset, dur))
            offset += dur
    return files


def _refine_interval(files: list[tuple[Path, float, float]], orig_start: float, orig_end: float) -> tuple[float, float, bool]:
    """Snap transcript start/end to actual acoustic speech onset/offset in separated dialogue.wav."""
    if not files:
        return orig_start, orig_end, False
    total = files[-1][1] + files[-1][2]
    win_start = max(0.0, orig_start - 0.05)
    win_end = min(total, orig_end + 0.15)
    if win_end <= win_start + 0.1:
        return orig_start, orig_end, False

    chunks = []
    sr = 0
    for fpath, fstart, fdur in files:
        fend = fstart + fdur
        if win_end <= fstart or win_start >= fend:
            continue
        info = sf.info(fpath)
        sr = info.samplerate
        s_idx = max(0, int(round((max(win_start, fstart) - fstart) * sr)))
        e_idx = min(info.frames, int(round((min(win_end, fend) - fstart) * sr)))
        if e_idx > s_idx:
            with sf.SoundFile(fpath) as reader:
                reader.seek(s_idx)
                chunks.append(reader.read(e_idx - s_idx, dtype='float32', always_2d=True).mean(axis=1))
    if not chunks or not sr:
        return orig_start, orig_end, False

    samples = np.concatenate(chunks)
    hop = max(1, int(round(0.01 * sr)))
    win = max(hop, int(round(0.02 * sr)))
    if len(samples) < win:
        return orig_start, orig_end, False

    rms = np.array(
        [float(np.sqrt(np.mean(np.square(samples[i:i + win], dtype=np.float64)))) for i in range(0, len(samples) - win + 1, hop)],
        dtype=np.float32,
    )
    peak = float(np.max(rms)) if len(rms) else 0.0
    if peak < 0.02:
        return orig_start, orig_end, False
    active = np.where(rms >= max(0.02, peak * 0.20))[0]
    if not len(active):
        return orig_start, orig_end, False

    onset = win_start + float(active[0]) * 0.01
    offset = win_start + float(active[-1]) * 0.01 + 0.02
    max_forward = max(orig_start, orig_end - 0.20)
    refined_start = min(max(onset, orig_start - 0.05), min(orig_start + 0.90, max_forward))
    refined_end = min(max(offset, refined_start + 0.15, orig_end - 0.20), orig_end + 0.15)
    return round(refined_start, 3), round(refined_end, 3), True


def _leading_silence(data, sr):
    active = np.flatnonzero(np.abs(data) > 0.005)
    return max(0, int(active[0]) - round(.060 * sr)) if len(active) else 0


def _trim_edge_silence(wav_path: Path) -> None:
    """Trim only leading near-zero silence so speech starts on onset without cutting off endings."""
    data, sr = sf.read(wav_path, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    start = _leading_silence(data, sr)
    if start > 0:
        tmp = wav_path.with_suffix('.trim.wav')
        sf.write(tmp, data[start:], sr, subtype='PCM_16')
        tmp.replace(wav_path)


def _restore_pauses(path: Path, seg: dict, events: list[dict], available: float) -> float:
    """Lengthen an existing quiet boundary only when the source actor paused there."""
    pauses = [e for e in events if e.get('kind') == 'pause' and e['end'] - e['start'] >= .20
              and seg['start'] < e['start'] < e['end'] < seg['end']]
    if not pauses:
        return 0.0
    samples, sr = sf.read(path, dtype='float32')
    room = int(available * sr) - len(samples)
    hop = sr // 100
    if room < 5 * hop or len(samples) < 30 * hop:
        return 0.0
    frames = samples[:len(samples) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    quiet = np.flatnonzero(rms < min(.002, float(rms.max()) * .015))
    runs = np.split(quiet, np.where(np.diff(quiet) != 1)[0] + 1)
    gaps = {int(run[len(run)//2]) * hop: len(run) * hop for run in runs
            if len(run) >= 8 and run[0] >= 10 and run[-1] < len(frames) - 10}
    additions = []
    for event in pauses:
        if not gaps or room < 5 * hop:
            break
        ratio = ((event['start'] + event['end']) / 2 - seg['start']) / (seg['end'] - seg['start'])
        expected = ratio * len(samples)
        pos = min(gaps, key=lambda p: abs(p - expected))
        if abs(pos - expected) > min(.4 * sr, .15 * len(samples)):
            continue
        extra = min(room, int(.45 * sr), int((event['end'] - event['start']) * sr) - gaps.pop(pos))
        if extra >= 5 * hop:
            additions.append((pos, extra))
            room -= extra
    for pos, extra in sorted(additions, reverse=True):
        samples[pos-hop:pos] *= np.linspace(1.0, 0.0, hop)
        samples[pos:pos+hop] *= np.linspace(0.0, 1.0, hop)
        samples = np.concatenate((samples[:pos], np.zeros(extra, dtype=np.float32), samples[pos:]))
    if additions:
        tmp = path.with_suffix('.pause.wav')
        sf.write(tmp, samples, sr, subtype='PCM_16')
        tmp.replace(path)
    return round(sum(extra for _, extra in additions) / sr, 3)


def time_stretch(source: Path, destination: Path, tempo: float, pitch_semitones: float = 0.0,
                 *, atempo_only=False) -> None:
    """Stretch audio tempo while preserving (or shifting for child age) pitch via FFmpeg."""
    if abs(tempo - 1.0) < 0.01 and abs(pitch_semitones) < 0.1:
        data, sr = sf.read(source, dtype='float32')
        tmp = destination.with_suffix('.tmp.wav')
        sf.write(tmp, data, sr, subtype='PCM_16')
        tmp.replace(destination)
        return

    tmp = destination.with_suffix('.tmp.wav')
    pitch_factor = 2.0 ** (pitch_semitones / 12.0)
    filters = [] if atempo_only else [f'rubberband=tempo={tempo:.6f}:pitch={pitch_factor:.6f}']
    if abs(pitch_semitones) < 0.1:
        filters.append(_atempo_chain(tempo))
    for filt in filters:
        cmd = [
            settings.ffmpeg_path,
            '-y',
            '-v',
            'error',
            '-i',
            str(source),
            '-filter:a',
            filt,
            '-ar',
            str(TARGET_SAMPLE_RATE),
            '-ac',
            '1',
            '-c:a',
            'pcm_s16le',
            str(tmp),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
            tmp.replace(destination)
            return
        except (OSError, subprocess.SubprocessError):
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f'FFmpeg time-stretch failed for {source.name}')


def _try_alternate_tempo(src, dest, tempo, item, check, duration, slot):
    """If stretching blurred a consonant, compare a second render at the same tempo."""
    from app.services.speech_verification import check_sync_audio

    alternative = dest.with_suffix('.alternate.wav')
    try:
        try:
            time_stretch(src, alternative, tempo, atempo_only=True)
        except (OSError, RuntimeError):
            return check, duration
        _trim_edge_silence(alternative)
        seconds = float(sf.info(alternative).duration)
        if seconds > max(duration, slot) + .025 or seconds < duration - .06:
            return check, duration
        other = check_sync_audio(alternative, item)
        if (other and other['aligned'] and other['recognized']
                and len(other['letterIssues']) < len(check['letterIssues'])
                and len(other['missingWords']) <= len(check['missingWords'])
                and other['unitErrors'] < check['unitErrors']):
            alternative.replace(dest)
            return dict(other, alternateTempo=True), seconds
        return check, duration
    finally:
        alternative.unlink(missing_ok=True)


def _finish(steps):
    try:
        next(steps)
    except StopIteration as done:
        return done.value
    raise RuntimeError('Unexpected wait during final alignment')


def _condense_and_resynthesize(*args, **kwargs):
    return _finish(_condensation_steps(*args, **kwargs))


def _condensation_steps(
    root: Path,
    context,
    seg: dict,
    perf: dict | None,
    tts_item: dict,
    slot_duration: float,
    glossary: list[dict],
    neighbors: list[dict],
    stream=None,
):
    """Shorten overly long Uzbek translation via Gemini and re-synthesize only that segment."""
    tts_dir = root / 'tts'
    seg_id = seg['id']
    wav_path = tts_dir / f'{seg_id}.wav'
    model_trans = settings.gemini_translation_model
    model_tts = tts_item.get('model') or settings.gemini_tts_model
    voice = tts_item.get('voice') or 'Charon'

    if not model_trans or not model_tts:
        info = sf.info(wav_path)
        return wav_path, info.duration, seg['text'], False

    prompt = (
        DIALOGUE_DIRECTION +
        'Shorten only currentUzbekText by removing redundancy. Keep the addressee, names, numbers, '
        'question form and emotional beat. Use neighbors for context only. Do not reduce a definite '
        'negative verb to -mas. If shortening would change meaning, return the original unchanged. '
        'Return JSON matching the schema.\nDATA\n'
        + json.dumps(
            dict(
                segmentId=seg_id,
                originalText=seg.get('originalText', ''),
                currentUzbekText=seg['text'],
                measuredSeconds=round(sf.info(wav_path).duration, 3),
                neighbors=neighbors,
                addressee=seg.get('addressee', ''),
                emotion=(perf or {}).get('emotion', 'neutral'),
                targetSeconds=round(slot_duration, 2),
                glossary=glossary,
            ),
            ensure_ascii=False,
        )
    )
    request = (
        root,
        model_trans,
        {
            'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': {
                'temperature': 0,
                'responseMimeType': 'application/json',
                'responseJsonSchema': response_schema(CondensedLine),
            },
        },
    )
    if stream is not None and not stream.finishing:
        # Only text generation runs in the background. Never run two Navoiy
        # decoders or modify the TTS manifest on a worker thread.
        task = stream.pool.submit(stream.request, context, request)
        stream.started += 1
        while not stream.finishing and not task.done():
            yield
        context.check_stop()
        response = task.result()
    else:
        response = context.generate(*request)
    if not response or not isinstance(response, dict):
        raise ValueError('Empty condensation response')
    candidate = response.get('candidates', [{}])[0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError('Incomplete condensation response')
    text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []) if not p.get('thought'))
    condensed = CondensedLine.model_validate_json(text)
    if condensed.segmentId != seg_id or not condensed.shortText.strip():
        raise ValueError('Invalid condensed segment ID or empty text')

    from app.services.tts import resolve_voice_attributes

    short = edit_dialogue(condensed.shortText, seg.get('originalText', ''))
    current = seg['text'].strip()
    old_duration = sf.info(wav_path).duration
    if not timing_edit_allowed(current, short, glossary):
        return wav_path, old_duration, current, False

    updated_seg = {**seg, 'text': short, 'annotatedText': timing_annotation(seg, short)}
    speaker_id = tts_item.get('speakerId', 'UNKNOWN')
    assigned = (context.doc.get('voiceAssignments') or {}).get(speaker_id) or {}
    key, render = prepare_take(root, context, updated_seg, perf, voice, model_tts, speaker_id, assigned)
    # A QC pass can run alignment again. Identical seeded Navoiy takes
    # rejected against the same duration need no second render.
    rejected = rejected_takes(root, context) if model_tts == 'navoiy-tts' else None
    attempt = fingerprint('timing-v1', seg_id, key, old_duration, tts_item.get('cacheKey'))
    if rejected is not None and attempt in rejected:
        context.skipped_timing = getattr(context, 'skipped_timing', 0) + 1
        return wav_path, old_duration, current, False
    raw_wav, meta = render()
    if ((meta.get('verification') or {}).get('needsReview') or meta.get('audioWarnings')
            or float(meta['durationSeconds']) >= old_duration - 0.05):
        if rejected is not None:
            reject(root, context, attempt)
        return wav_path, old_duration, current, False
    tmp_wav = wav_path.with_suffix('.tmp')
    tmp_wav.write_bytes(raw_wav)
    tmp_wav.replace(wav_path)
    update_take(root, seg_id, voice, key, meta)
    tts_item.update(meta, cacheKey=key, cached=False, voice=voice)
    return wav_path, float(meta['durationSeconds']), updated_seg['text'], True


class AlignmentStream:
    """Advance a fresh local job on the pipeline thread between completed WAVs."""

    def __init__(self, path, context, rows):
        self.rows = rows
        self.finishing = False
        self.started = 0
        self.request_seconds = 0.0
        self.processing_seconds = 0.0
        self.pool = context.resources.enter_context(ThreadPoolExecutor(max_workers=1))
        self.steps = _alignment_steps(path, context, self)
        context.resources.callback(self.steps.close)

    def request(self, context, request):
        started = perf_counter()
        try:
            return context.generate(*request)
        finally:
            self.request_seconds += perf_counter() - started

    def advance(self):
        started = perf_counter()
        next(self.steps)
        self.processing_seconds += perf_counter() - started

    def finish(self):
        self.finishing = True
        result = _finish(self.steps)
        result.update(earlyTimingRequests=self.started, earlyRequestSeconds=round(self.request_seconds, 3),
                      syncDuringTtsSeconds=round(self.processing_seconds, 3))
        return result


def align_speech(path: Path, context) -> dict:
    stream = getattr(context, 'alignment_stream', None)
    if stream is not None:
        del context.alignment_stream
        return stream.finish()
    return _finish(_alignment_steps(path, context))


def _alignment_steps(path, context, stream=None):
    """Align per-segment TTS audio to original video dialogue timeline."""
    root = path.parent.parent
    translation_path = root / 'translated/dialogue_uz.json'
    tts_manifest_path = root / 'tts/manifest.json'
    if not translation_path.is_file() or not tts_manifest_path.is_file():
        raise ValueError('Translation and TTS manifest are required before synchronization')

    translation = json.loads(translation_path.read_text(encoding='utf-8'))
    segments = sorted(translation.get('segments', []), key=lambda s: (float(s['start']), s['id']))
    glossary = translation.get('glossary', [])

    if stream is None:
        tts_manifest = json.loads(tts_manifest_path.read_text(encoding='utf-8'))
        tts_by_id = {item['segmentId']: item for item in tts_manifest.get('segments', [])}
    else:
        tts_by_id = {}

    emotions_path = root / 'transcripts/emotions.json'
    emotions_by_id = {}
    if emotions_path.is_file():
        emotions_data = json.loads(emotions_path.read_text(encoding='utf-8'))
        emotions_by_id = {p['segmentId']: p for p in emotions_data.get('performances', [])}

    scenes_list = []
    frames_manifest_path = root / 'frames/manifest.json'
    if frames_manifest_path.is_file():
        try:
            scenes_list = json.loads(frames_manifest_path.read_text(encoding='utf-8')).get('scenes', [])
        except Exception:
            scenes_list = []

    sync_dir = root / 'sync'
    seg_dir = sync_dir / 'segments'
    if seg_dir.resolve() != seg_dir or sync_dir.is_junction() or seg_dir.is_junction():
        raise ValueError('Invalid sync directory')
    seg_dir.mkdir(parents=True, exist_ok=True)

    cache = getattr(context, 'alignment_cache', None)
    if cache is None:
        cache = context.alignment_cache = {}
        previous = read_records(sync_dir / 'manifest.json').get('segments')
        for row in previous if isinstance(previous, list) else []:
            try:
                sid = row['segmentId']
                if not SAFE_ID.fullmatch(sid):
                    continue
                saved = row['reuse']
                duration = float(saved['duration'])
                pause = float(row['addedPauseSeconds'])
                if (not 0 < duration < 3600 or not 0 <= pause <= duration
                        or saved['audit'] != fingerprint(duration, pause, row['speechCheck'])):
                    continue
                cache[seg_dir / f'{sid}.wav'] = (
                    bytes.fromhex(saved['input']), bytes.fromhex(saved['output']),
                    duration, pause, row['speechCheck'])
            except (KeyError, TypeError, ValueError):
                continue
    skipped_before = getattr(context, 'skipped_timing', 0)
    reused = 0
    aligned_items = []
    dialogue_files = _dialogue_files(root, context)
    prev_speaker = None
    prev_text = ''
    prev_end = 0.0
    prev_orig_end = 0.0
    video_duration = float(context.doc.get('durationSeconds') or 0.0)
    max_end = video_duration

    for index, seg in enumerate(segments):
        context.check_stop()
        if stream is not None:
            # The following speaker determines the required gap. Do not
            # predict either the slot or the result of an earlier edit.
            while not stream.finishing and len(stream.rows) <= index + 1:
                yield
            for row in stream.rows[index:index+2]:
                tts_by_id[row['segmentId']] = row
        if stream is None or stream.finishing:
            context.report(int(90 * index / max(1, len(segments))))
        seg_id = seg['id']
        if not SAFE_ID.match(seg_id):
            raise ValueError(f'Unsafe segment ID: {seg_id}')
        tts_item = tts_by_id.get(seg_id)
        if not tts_item or tts_item.get('status') != 'done' or not tts_item.get('file'):
            raise ValueError(f'Missing completed TTS audio for {seg_id}')
        src_wav = (root / tts_item['file']).resolve()
        if not src_wav.is_relative_to((root / 'tts').resolve()) or not src_wav.is_file():
            raise ValueError(f'Invalid TTS file for {seg_id}')

        orig_start, orig_end, onset_refined = _refine_interval(dialogue_files, float(seg['start']), float(seg['end']))
        speaker_id = tts_item.get('speakerId', 'UNKNOWN')
        next_seg = segments[index + 1] if index + 1 < len(segments) else None
        if next_seg is not None and float(seg['end']) <= float(next_seg['start']) + 0.05:
            next_speaker = (tts_by_id.get(next_seg['id']) or {}).get('speakerId', 'UNKNOWN')
            next_gap = (
                BREATH_PAUSE_GAP
                if (
                    next_speaker == speaker_id
                    and seg['text'].rstrip().endswith(('.', '!', '?', '…'))
                    and float(next_seg['start']) - float(seg['end']) >= 0.15
                )
                else 0.04
            )
            orig_end = min(orig_end, max(orig_start + 0.15, float(next_seg['start']) - next_gap))
        orig_overlapped = orig_start < prev_orig_end - 0.05
        same_speaker_sentence_break = (
            speaker_id == prev_speaker
            and prev_text.rstrip().endswith(('.', '!', '?', '…'))
            and (orig_start - prev_orig_end) >= 0.15
        )
        required_gap = BREATH_PAUSE_GAP if same_speaker_sentence_break else SAME_SPEAKER_GAP
        overlap_with_prev = orig_start < prev_end + (required_gap if not orig_overlapped else 0.0)
        aligned_start = orig_start
        if overlap_with_prev and (not orig_overlapped or speaker_id == prev_speaker or speaker_id == 'UNKNOWN'):
            aligned_start = prev_end + required_gap

        scene_end = None
        for sc in scenes_list:
            sc_start = float(sc.get('start', 0.0))
            sc_end = float(sc.get('end', 0.0))
            if sc_start - 0.05 <= orig_start < sc_end and orig_end <= sc_end + 0.15:
                scene_end = sc_end
                break

        # A subtitle end or a shot change is not necessarily a new speaker. Borrow
        # only nearby silence and leave a gap before the next non-overlapping turn.
        next_start = float(next_seg['start']) if next_seg else None
        deadline = speech_deadline(orig_end, next_start, video_duration)
        eleven = context.doc.get('ttsProvider') == 'elevenlabs'
        if eleven and next_start is not None and next_start > orig_end + 1.14:
            # Use nearby silence before accelerating, still respecting shots and replies.
            deadline = max(deadline, min(orig_end + 1.45, next_start - .14))
        if scene_end is not None:
            deadline = min(deadline, max(orig_end, scene_end + 0.12))
        if next_start is not None and float(seg['end']) <= next_start + 0.05:
            deadline = min(deadline, next_start - next_gap)
        if video_duration:
            deadline = min(deadline, video_duration)
        slot_duration = max(0.1, deadline - aligned_start)
        tts_duration = float(sf.info(src_wav).duration)
        if eleven and not orig_overlapped:
            from app.services.eleven_direction import lead_duration
            lead = lead_duration(seg, emotions_by_id.get(seg_id) or {}, tts_item.get('speechStyle'))
            if lead:
                # An identified breath may start before a camera cut. Never move
                # it earlier than the original cue or over the previous speaker.
                earliest = max(0, prev_end + required_gap if prev_end else 0,
                               float(seg['start']) - lead)
                aligned_start = min(aligned_start, max(earliest, orig_start - lead))
                slot_duration = max(.1, deadline - aligned_start)
        condensed = False
        regenerated = False
        used_text = seg['text']

        if (context.doc.get('ttsProvider') != 'elevenlabs'
                and not seg.get('manualEdited') and not seg.get('timingEdited') and not seg.get('takeRevision')
                and len(used_text.split()) >= 5 and tts_duration > slot_duration * 1.25
                and tts_duration - slot_duration >= 0.70):
            neighbors = [{'original': other.get('originalText', ''), 'uz': other['text']}
                         for other in segments[max(0, index-1):index+2] if other is not seg]
            try:
                src_wav, tts_duration, used_text, regenerated = yield from _condensation_steps(
                    root, context, seg, emotions_by_id.get(seg_id), tts_item, slot_duration, glossary, neighbors, stream
                )
                if regenerated:
                    seg.update(beforeTimingEdit=seg['text'], text=used_text, annotatedText=timing_annotation(seg, used_text),
                               timingEdited=True, **duration_advisory(used_text, slot_duration))
                    condensed = True
                    # The new WAV and manifest already exist. Checkpoint its
                    # script before a pause can restart alignment on old text.
                    tmp_trans = translation_path.with_suffix('.tmp')
                    tmp_trans.write_text(json.dumps(translation, ensure_ascii=False, indent=2), encoding='utf-8')
                    tmp_trans.replace(translation_path)
            except (AIError, ValueError):
                # Retain the reviewed line on an unsuccessful timing edit.
                pass

        if not orig_overlapped and aligned_start + tts_duration > deadline:
            # A small lead-in can preserve the final syllable at natural speed.
            lead = 0.60 if video_duration and deadline >= video_duration else 0.14
            if eleven and not seg.get('timingEdited'):
                # Only borrow space for real overflow; never cross the previous
                # turn, a shot boundary, or the earlier of the two onset estimates.
                boundary = sc_start if scene_end is not None else 0.
                floor = max(boundary, float(seg['start']) - .32, orig_start - .55)
                lead = max(0, orig_start - floor)
            earliest = max(0.0, orig_start - lead, prev_end + required_gap if prev_end else 0.0)
            aligned_start = min(aligned_start, max(earliest, deadline - tts_duration))
            slot_duration = max(0.1, deadline - aligned_start)
        audible_duration = tts_duration
        if eleven and tts_duration > slot_duration:
            # The same leading padding is removed after stretching.
            samples, sr = sf.read(src_wav, dtype='float32', always_2d=True)
            audible_duration -= _leading_silence(samples.mean(axis=1), sr) / sr
        ratio = audible_duration / slot_duration
        fragile = eleven and any(tag in ('whispers','softly','tearful','crying','breathy','hushed')
                                 for tag in tts_item.get('speechStyle', []))
        limit = 1.055 if fragile else MAX_NATURAL_TEMPO
        tempo = min(ratio, limit) if ratio > 1.01 else 1.0

        from app.services.tts import resolve_voice_attributes

        assigned_sp = ((context.doc.get('voiceAssignments') or {}).get(speaker_id) or {})
        eff_prov = 'elevenlabs' if eleven else ('navoiy' if ((context.doc.get('ttsProvider') or settings.tts_provider) == 'navoiy' or tts_item.get('model') == 'navoiy-tts') else 'gemini')
        _, _, pitch_semitones = resolve_voice_attributes(
            tts_item.get('voice', ''), assigned_sp, provider=eff_prov, is_override=bool(seg.get('voiceOverride'))
        )
        out_wav = seg_dir / f'{seg_id}.wav'
        perf = emotions_by_id.get(seg_id) or {}
        # QC can rebuild the timeline after replacing one take. Recheck every
        # timing decision but reuse an unchanged waveform and its speech audit.
        signature = hashlib.sha256(src_wav.read_bytes())
        signature.update(json.dumps([
            'align-v1', TARGET_SAMPLE_RATE, tts_item.get('cacheKey'), used_text,
            tempo, pitch_semitones, slot_duration, tts_duration, seg['start'], seg['end'],
            perf.get('events', []), tts_item.get('spokenText'), tts_item.get('verification'),
        ], sort_keys=True).encode())
        signature = signature.digest()
        cached = cache.get(out_wav)
        if (cached and cached[0] == signature and out_wav.is_file() and out_wav.resolve() == out_wav
                and hashlib.sha256(out_wav.read_bytes()).digest() == cached[1]):
            _, _, aligned_duration, added_pause, speech_check = cached
            reused += 1
        else:
            time_stretch(src_wav, out_wav, tempo, pitch_semitones=pitch_semitones)
            _trim_edge_silence(out_wav)
            added_pause = _restore_pauses(out_wav, seg, perf.get('events', []), slot_duration)
            aligned_duration = float(sf.info(out_wav).duration)
            speech_check = None
            if (tts_item.get('verification') or {}).get('mode') == 'local' and (
                    tempo > 1.01 or abs(pitch_semitones) >= .1 or added_pause or aligned_duration < tts_duration - .06):
                from app.services.speech_verification import check_sync_audio
                speech_check = check_sync_audio(out_wav, tts_item)
                if (speech_check and speech_check.get('letterIssues') and tempo > 1.01
                        and abs(pitch_semitones) < .1 and not added_pause):
                    speech_check, aligned_duration = _try_alternate_tempo(
                        src_wav, out_wav, tempo, tts_item, speech_check, aligned_duration, slot_duration)
            cache[out_wav] = (signature, hashlib.sha256(out_wav.read_bytes()).digest(),
                              aligned_duration, added_pause, speech_check)

        aligned_end = round(aligned_start + aligned_duration, 3)
        needs_review = (aligned_end > deadline + 0.08 or aligned_start > orig_start + 0.25
                        or (video_duration > 0 and aligned_end > video_duration + 0.01))
        max_end = max(max_end, aligned_end)
        prev_speaker = speaker_id
        prev_text = used_text
        prev_end = aligned_end
        prev_orig_end = orig_end

        pause_count = sum(1 for ev in perf.get('events', []) if ev.get('kind') == 'pause')

        aligned_items.append(
            dict(
                segmentId=seg_id,
                speakerId=speaker_id,
                originalStart=orig_start,
                originalEnd=orig_end,
                originalDuration=round(orig_end - orig_start, 3),
                availableSeconds=round(slot_duration, 3),
                overflowSeconds=round(max(0.0, aligned_end - deadline), 3),
                ttsDuration=round(tts_duration, 3),
                alignedStart=round(aligned_start, 3),
                alignedEnd=aligned_end,
                alignedDuration=round(aligned_duration, 3),
                tempo=round(tempo, 3),
                condensed=condensed,
                regenerated=regenerated,
                overlapWithPrevious=overlap_with_prev,
                acousticOnsetRefined=onset_refined,
                preservedPauses=pause_count,
                addedPauseSeconds=added_pause,
                speechCheck=speech_check,
                reuse=dict(input=signature.hex(), output=cache[out_wav][1].hex(),
                           duration=aligned_duration,
                           audit=fingerprint(float(aligned_duration), float(added_pause), speech_check)),
                sourceKey=tts_item.get('cacheKey'),
                needsReview=needs_review,
                file=f'sync/segments/{seg_id}.wav',
            )
        )

    if stream is not None and not stream.finishing:
        yield

    # Assemble single 24 kHz mono synchronized speech track on timeline.
    total_samples = max(1, int(round(max_end * TARGET_SAMPLE_RATE)))
    mix = np.zeros(total_samples, dtype=np.float32)
    for item in aligned_items:
        seg_audio, sr = sf.read(root / item['file'], dtype='float32')
        if seg_audio.ndim > 1:
            seg_audio = seg_audio.mean(axis=1)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f'Unexpected sample rate {sr} in {item["file"]}')
        fade = min(len(seg_audio) // 4, int(round(0.015 * TARGET_SAMPLE_RATE)))
        if fade > 1:
            seg_audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg_audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        start_idx = max(0, int(round(item['alignedStart'] * TARGET_SAMPLE_RATE)))
        end_idx = start_idx + len(seg_audio)
        if end_idx > len(mix):
            mix = np.pad(mix, (0, end_idx - len(mix)))
        mix[start_idx:end_idx] += seg_audio

    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.99:
        mix = mix * (0.99 / peak)

    speech_wav = sync_dir / 'dubbed_speech.wav'
    tmp_speech = speech_wav.with_suffix('.tmp.wav')
    sf.write(tmp_speech, mix, TARGET_SAMPLE_RATE, subtype='PCM_16')
    tmp_speech.replace(speech_wav)

    manifest_payload = dict(
        sampleRate=TARGET_SAMPLE_RATE,
        channels=1,
        durationSeconds=round(len(mix) / TARGET_SAMPLE_RATE, 3),
        file='sync/dubbed_speech.wav',
        segments=aligned_items,
    )
    tmp_manifest = sync_dir / 'manifest.tmp'
    tmp_manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp_manifest.replace(sync_dir / 'manifest.json')
    context.report(100)

    return dict(
        file='sync/manifest.json',
        audioFile='sync/dubbed_speech.wav',
        segmentCount=len(aligned_items),
        reusedAudioCount=reused,
        skippedRejectedTakes=getattr(context, 'skipped_timing', 0) - skipped_before,
        condensedCount=sum(1 for i in aligned_items if i['condensed']),
        stretchedCount=sum(1 for i in aligned_items if i['tempo'] > 1.01),
        overlapCount=sum(1 for i in aligned_items if i['overlapWithPrevious']),
        reviewCount=sum(1 for i in aligned_items if i['needsReview']),
        durationSeconds=manifest_payload['durationSeconds'],
    )
