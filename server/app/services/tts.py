"""Per-segment Uzbek speech synthesis with Navoiy or Gemini and a per-job cache."""
import hashlib
import json
import re
import wave
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from app.core.config import settings
from app.services.gemini_client import AIError
from app.services.gemini_tts import build_tts_payload, build_tts_prompt, decode_tts_audio
from app.services.take_selection import dialogue_stem_files

SAFE_ID = re.compile(r'^[A-Za-z0-9._-]+$')


@dataclass(frozen=True)
class TakeRequest:
    root: Path
    context: object
    segment: dict
    performance: dict
    voice: str
    model: str
    speaker_id: str
    gender: str
    age: str
    verification: tuple
    repair: bool
    references: dict | None = None


class SpeechProvider(Protocol):
    def prepare(self, request: TakeRequest) -> tuple[str, dict, Callable[[], tuple[bytes, dict]]]:
        """Return the prompt, cache parameters and a lazy verified WAV renderer."""
        ...


def _adapter(provider: str) -> SpeechProvider:
    if provider == 'elevenlabs':
        from app.services import elevenlabs_tts
        return elevenlabs_tts
    if provider == 'gemini':
        from app.services import gemini_tts
        return gemini_tts
    if provider == 'navoiy':
        from app.services import navoiy_tts
        return navoiy_tts
    raise ValueError(f'Unsupported TTS provider: {provider}')


class Tts(Protocol):
    def synthesize(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...


def resolve_voice_attributes(
    voice: str,
    assigned: dict | None,
    provider: str = 'gemini',
    is_override: bool = False,
) -> tuple[str, str, float]:
    """Return (gender, ageGroup, pitchShiftSemitones), honoring overridden voice metadata when set."""
    assigned = assigned or {}
    if is_override and voice:
        if provider == 'elevenlabs':
            return assigned.get('gender', 'unknown'), assigned.get('ageGroup', 'unknown'), 0.0
        if provider == 'navoiy':
            from app.services.navoiy_tts import all_navoiy_voices

            prof = all_navoiy_voices().get(voice) or {}
            return (
                prof.get('gender') or assigned.get('gender', 'unknown'),
                prof.get('ageGroup') or assigned.get('ageGroup', 'unknown'),
                float(prof.get('pitchShiftSemitones', 0.0)),
            )
        from app.services.voice_manager import VOICE_PROFILES

        g_info = VOICE_PROFILES.get(voice)
        if g_info:
            return g_info[0], g_info[1], 0.0
    return (
        assigned.get('gender', 'unknown'),
        assigned.get('ageGroup', 'unknown'),
        float(assigned.get('pitchShiftSemitones', 0.0)),
    )


def _resolve_voice(segment: dict, assignments: dict, default_model: str) -> tuple[str, str, str]:
    speaker_ids = segment.get('speakerIds') or []
    override = segment.get('voiceOverride')
    first_sid = next((sid for sid in speaker_ids if sid in assignments), None) or (
        'UNKNOWN' if 'UNKNOWN' in assignments else next(iter(assignments), 'UNKNOWN')
    )
    if override:
        entry = assignments.get(first_sid) or {}
        return first_sid, str(override), entry.get('model') or default_model
    for sid in speaker_ids:
        if sid in assignments:
            entry = assignments[sid]
            return sid, entry['voice'], entry.get('model') or default_model
    if 'UNKNOWN' in assignments:
        entry = assignments['UNKNOWN']
        return 'UNKNOWN', entry['voice'], entry.get('model') or default_model
    if assignments:
        first_id, entry = next(iter(assignments.items()))
        return first_id, entry['voice'], entry.get('model') or default_model
    return 'UNKNOWN', 'Charon', default_model


def _cache_key(model: str, voice: str, text: str, prompt: str, gen_config: dict, provider: str = 'gemini') -> str:
    body = json.dumps(
        dict(provider=provider, model=model, voice=voice, text=text, prompt=prompt, generationConfig=gen_config),
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode('utf-8')).hexdigest()


def _valid_cached_wav(wav_path: Path) -> dict | None:
    if not wav_path.is_file() or wav_path.resolve() != wav_path:
        return None
    try:
        with wave.open(str(wav_path), 'rb') as wav:
            frames = wav.getnframes()
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            if not frames or channels != 1:
                return None
            return dict(
                sampleRate=sample_rate,
                channels=channels,
                frames=frames,
                durationSeconds=round(frames / sample_rate, 3),
            )
    except Exception:
        return None


def _write_manifest(output_dir: Path, payload: dict) -> None:
    tmp = output_dir / 'manifest.tmp'
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(output_dir / 'manifest.json')


def prepare_take(root, context, segment, perf, voice, model, speaker_id, assigned,
                 *, refs=None, stems=None, repair=False, neighbors=None):
    """Return a stable cache key and lazy renderer for initial, timing and QC passes."""
    from app.services.speaker_detection import read_clip
    from app.services.speech_verification import verifier_identity
    from app.services.take_selection import delivery_features

    provider = context.doc.get('ttsProvider') or settings.tts_provider
    if model == 'navoiy-tts':
        provider = 'navoiy'
    gender, age, _ = resolve_voice_attributes(
        voice, assigned, provider=provider, is_override=bool(segment.get('voiceOverride'))
    )
    identity = verifier_identity()
    start, end = float(segment['start']), float(segment['end'])
    source = {}
    clip = None
    if stems is None:
        stems = dialogue_stem_files(root)
    if stems and (identity[0] == 'local' or provider == 'gemini') and end > start:
        try:
            clip = read_clip(stems, start, end)
            if identity[0] == 'local':
                source = delivery_features(clip)
        except (ValueError, OSError):
            pass
    perf = dict(perf or {}, targetSeconds=round(end-start, 4), sourceDelivery=source,
                scriptText=segment['text'], takeRevision=segment.get('takeRevision', 0))
    if provider == 'navoiy':
        model = 'navoiy-tts'
    elif provider == 'gemini':
        from app.services.gemini_prosody import direct
        if neighbors is None:
            # Timing edits and QC repairs also need the adjacent turns.
            script = root / 'translated/dialogue_uz.json'
            if script.is_file():
                lines = json.loads(script.read_text(encoding='utf-8'))['segments']
                for i, line in enumerate(lines):
                    if line['id'] == segment['id']:
                        neighbors = (lines[i-1] if i else None, lines[i+1] if i+1 < len(lines) else None)
                        break
        perf = direct(segment, perf, clip, *(neighbors or (None, None)))
    if provider == 'elevenlabs':
        perf['neighbors'] = neighbors
    request = TakeRequest(root, context, segment, perf, voice, model, speaker_id, gender, age,
                          identity, repair, refs)
    prompt, config, run = _adapter(provider).prepare(request)
    key = _cache_key(model, voice, segment['text'], prompt, config, provider=provider)
    return key, run


def update_take(root, sid, voice, key, meta):
    """Update the manifest after a timing edit or a fresh QC take."""
    target = root / 'tts'
    if not (target / 'manifest.json').is_file():
        return
    manifest = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
    for item in manifest['segments']:
        if item['segmentId'] == sid:
            item.update(meta)
            item.update(voice=voice, cacheKey=key, cached=False)
            _write_manifest(target, manifest)
            return


def _navoiy_line(root, context, seg, assignments, perf, refs, stems):
    speaker, voice, _ = _resolve_voice(seg, assignments, 'navoiy-tts')
    assigned = assignments.get(speaker) or {}
    voice = voice or assigned.get('voice') or 'navoiy_clone'
    key, render = prepare_take(root, context, seg, perf, voice, 'navoiy-tts', speaker, assigned,
                               refs=refs, stems=stems)
    return speaker, voice, key, render


def render_reviewed_lines(path, context, lines, finished):
    """Use translation wait time only for approved batches on a fresh local job."""
    from app.services.navoiy_tts import extract_speaker_references
    from app.services.voice_manager import cast

    root = path.parent.parent
    if finished.is_set() or len(context.early_speech) >= 24:
        return
    speakers = context.results['detecting_speakers']['output']['speakers']
    assignments = cast(speakers, context.doc.get('voiceAssignments'), 'navoiy-tts',
                       provider='navoiy', defaults=context.doc.get('navoiyVoices'))
    data = json.loads((root/'transcripts/emotions.json').read_text(encoding='utf-8'))
    emotions = {p['segmentId']: p for p in data['performances']}
    stems = dialogue_stem_files(root)
    refs = extract_speaker_references(root)
    for seg in lines:
        if finished.is_set() or len(context.early_speech) >= 24:
            break
        sid = seg['id']
        if not SAFE_ID.fullmatch(sid):
            continue
        context.check_stop()
        _, _, key, render = _navoiy_line(root, context, seg, assignments, emotions.get(sid), refs, stems)
        context.early_speech[sid] = (key, render())


def synthesize(path: Path, context) -> dict:
    """Synthesize dialogue with the provider selected for this job."""
    from app.workers.pipeline import Paused
    root = path.parent.parent
    translation_path = root / 'translated/dialogue_uz.json'
    if not translation_path.is_file():
        raise ValueError('Translated dialogue not found')
    translation = json.loads(translation_path.read_text(encoding='utf-8'))
    segments = translation.get('segments', [])

    emotions_path = root / 'transcripts/emotions.json'
    emotions_by_id = {}
    if emotions_path.is_file():
        emotions_data = json.loads(emotions_path.read_text(encoding='utf-8'))
        emotions_by_id = {p['segmentId']: p for p in emotions_data.get('performances', [])}

    output_dir = root / 'tts'
    output_dir.mkdir(exist_ok=True)
    if output_dir.resolve() != output_dir or output_dir.is_junction():
        raise ValueError('Invalid TTS output directory')

    manifest_path = output_dir / 'manifest.json'
    previous_items = {}
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding='utf-8'))
            previous_items = {item['segmentId']: item for item in old.get('segments', []) if 'segmentId' in item}
        except Exception:
            previous_items = {}

    assignments = context.doc.get('voiceAssignments') or {}
    provider = context.doc.get('ttsProvider') or settings.tts_provider
    default_model = 'navoiy-tts' if provider == 'navoiy' else settings.gemini_tts_model
    if provider == 'elevenlabs':
        from app.services.elevenlabs_tts import MODEL
        default_model = MODEL
    from app.services.speech_verification import get_verifier, verifier_identity

    verifier = get_verifier(verifier_identity())
    if (provider == 'gemini' and settings.gemini_cuda_verifier and verifier is not None
            and hasattr(context, 'resources')):
        verifier.accelerate_for_job(context.resources)
    stems = dialogue_stem_files(root)
    navoiy_refs = None
    if provider == 'navoiy':
        from app.services.navoiy_tts import extract_speaker_references
        navoiy_refs = extract_speaker_references(root)
    results = []
    cached_hits = 0
    prepared_hits = 0
    generated_count = 0
    failed_count = 0

    from app.services.gemini_client import ordered_requests

    stream = None
    stages = [stage.name for stage in getattr(context, 'stages', ())]
    if (provider == 'navoiy' and not manifest_path.exists() and hasattr(context, 'resources')
            and 'synthesizing_tts' in stages
            and stages[stages.index('synthesizing_tts')+1:][:1] == ['synchronizing_audio']
            and len(segments) > 2 and len({seg['id'] for seg in segments}) == len(segments)
            and segments == sorted(segments, key=lambda seg: (float(seg['start']), seg['id']))):
        from app.services.synchronization import AlignmentStream
        stream = AlignmentStream(path, context, results)

    def render_line(index):
        nonlocal prepared_hits
        seg = segments[index]
        seg_id = seg['id']
        if not SAFE_ID.match(seg_id):
            raise ValueError(f'Unsafe segment ID: {seg_id}')
        perf = emotions_by_id.get(seg_id)
        if provider == 'navoiy':
            model = 'navoiy-tts'
            speaker_id, voice, key, render = _navoiy_line(
                root, context, seg, assignments, perf, navoiy_refs, stems)
        else:
            speaker_id, voice, model = _resolve_voice(seg, assignments, default_model)
            assigned = assignments.get(speaker_id) or {}
            key, render = prepare_take(root, context, seg, perf, voice, model, speaker_id, assigned,
                                       stems=stems, neighbors=(segments[index-1] if index else None,
                                                              segments[index+1] if index+1 < len(segments) else None))

        wav_path = output_dir / f'{seg_id}.wav'
        prev = previous_items.get(seg_id)

        if prev and prev.get('status') == 'done' and prev.get('cacheKey') == key:
            meta = _valid_cached_wav(wav_path)
            if meta is not None:
                cached = {**prev, **meta, 'cached': True, 'speakerId': speaker_id,
                          'voice': voice, 'file': f'tts/{seg_id}.wav'}
                return cached, None, None
        try:
            edited = getattr(context, 'edited_speech', {}).pop(seg_id, None) if provider == 'navoiy' else None
            if edited and edited[0] == key:
                prepared_hits += 1
                return None, (seg_id, speaker_id, voice, model, key, wav_path), edited[1]
            early = getattr(context, 'early_speech', {}).pop(seg_id, None) if provider == 'navoiy' else None
            result = early[1] if early and early[0] == key else render()
        except Exception as exc:
            # Keep checkpoint and error handling on the pipeline thread.
            result = exc
        return None, (seg_id, speaker_id, voice, model, key, wav_path), result

    # Local synthesis owns a single GPU decoder and process-wide sampling state.
    workers = settings.gemini_parallel_requests if provider == 'gemini' else 1
    if provider == 'elevenlabs':
        workers = settings.elevenlabs_parallel_requests
    if any((a or {}).get('model') == 'navoiy-tts' for a in assignments.values()):
        workers = 1
    lines = ordered_requests(range(len(segments)), render_line, context.check_stop, workers=workers)
    with closing(lines):
        for index, (cached, info, result) in enumerate(lines):
            context.report(int(100 * index / max(1, len(segments))))
            if cached is not None:
                cached_hits += 1
                results.append(cached)
                continue
            seg_id, speaker_id, voice, model, key, wav_path = info
            try:
                if isinstance(result, Exception):
                    raise result
                raw_wav, meta = result
                pending_audio = meta.pop('pendingAudio', None) if provider == 'elevenlabs' else None
                tmp_wav = wav_path.with_suffix('.tmp')
                tmp_wav.write_bytes(raw_wav)
                tmp_wav.replace(wav_path)
                generated_count += 1
                results.append(dict(
                    segmentId=seg_id,
                    speakerId=speaker_id,
                    voice=voice,
                    model=model,
                    file=f'tts/{seg_id}.wav',
                    cacheKey=key,
                    status='done',
                    cached=False,
                    **meta,
                ))
                _write_manifest(output_dir, dict(provider=provider, model=default_model, segments=results))
                if pending_audio and re.fullmatch('[0-9a-f]{64}', pending_audio):
                    pending_path = output_dir / 'eleven-pending' / (pending_audio + '.pcm')
                    if pending_path.resolve() == pending_path:
                        try:
                            pending_path.unlink(missing_ok=True)
                        except OSError:
                            pass
            except Paused:
                raise
            except AIError as exc:
                failed_count += 1
                results.append(dict(
                    segmentId=seg_id,
                    speakerId=speaker_id,
                    voice=voice,
                    model=model,
                    file=None,
                    cacheKey=key,
                    status='failed',
                    error=str(exc),
                ))
                # Preserve all already-completed segments in manifest before stopping.
                for rem in segments[index + 1:]:
                    if rem['id'] in previous_items and previous_items[rem['id']].get('status') == 'done':
                        results.append(previous_items[rem['id']])
                _write_manifest(output_dir, dict(provider=provider, model=default_model, segments=results))
                raise
            except Exception as exc:
                failed_count += 1
                results.append(dict(
                    segmentId=seg_id,
                    speakerId=speaker_id,
                    voice=voice,
                    model=model,
                    file=None,
                    cacheKey=key,
                    status='failed',
                    error=str(exc),
                ))
                _write_manifest(output_dir, dict(provider=provider, model=default_model, segments=results))

            if stream is not None and not failed_count and index + 1 < len(segments):
                stream.advance()

    _write_manifest(output_dir, dict(provider=provider, model=default_model, segments=results))
    if failed_count:
        raise ValueError(f'{failed_count} ta segment uchun TTS audio generatsiyasi yakunlanmadi')

    if stream is not None:
        context.alignment_stream = stream
    total_duration = round(sum(item.get('durationSeconds', 0.0) for item in results), 3)
    return dict(
        file='tts/manifest.json',
        segmentCount=len(results),
        generatedCount=generated_count,
        cachedCount=cached_hits,
        preparedEditCount=prepared_hits,
        **({'elevenInputCharacters': sum(i.get('inputCharacters', 0) for i in results
                                        if not i.get('cached'))} if provider == 'elevenlabs' else {}),
        failedCount=failed_count,
        totalDurationSeconds=total_duration,
    )
