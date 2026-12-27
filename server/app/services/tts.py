"""Per-segment Uzbek speech synthesis with Navoiy or Gemini and a per-job cache."""
import base64
import hashlib
import io
import json
import re
import wave
from pathlib import Path
from typing import Protocol

from app.core.config import settings
from app.services.gemini_client import AIError

SAFE_ID = re.compile(r'^[A-Za-z0-9._-]+$')

EMOTION_HINTS = {
    'neutral': 'calm, natural conversational tone',
    'happy': 'warm, cheerful, smiling tone',
    'fear': 'tense, anxious, slightly trembling voice',
    'anger': 'sharp, firm, angry tone',
    'surprise': 'startled, expressive, surprised tone',
    'sadness': 'sorrowful, heavy, subdued tone',
    'sarcasm': 'dry, ironic, subtly mocking tone',
    'excitement': 'energetic, enthusiastic, animated tone',
    'unclear': 'natural balanced tone',
}

DELIVERY_HINTS = {
    'normal': '',
    'laughing': 'speak with natural audible laughter or chuckle woven into the voice',
    'crying': 'speak with tearful, trembling, choked crying emotion',
    'shouting': 'project loudly and forcefully as if shouting in intense emotion',
    'whispering': 'speak very softly in a quiet, intimate whisper',
    'breathy': 'speak with an airy, breathless, urgent vocal quality',
    'staccato': 'articulate each word distinctly and deliberately, word-by-word with crisp separation',
}

SPEED_HINTS = {
    'slow': 'Speak slowly and deliberately.',
    'normal': 'Speak at a natural conversational pace.',
    'fast': 'Speak briskly and energetically.',
    'variable': 'Vary the speaking pace naturally according to the emotion.',
    'unclear': 'Speak at a natural conversational pace.',
}


class Tts(Protocol):
    def synthesize(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...


def decode_tts_audio(response: dict) -> tuple[bytes, dict]:
    """Decode Gemini TTS inlineData into validated 24 kHz mono WAV bytes and metadata."""
    candidate = response.get('candidates', [{}])[0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError('Incomplete TTS response')
    parts = candidate.get('content', {}).get('parts', [])
    inline = next((p['inlineData'] for p in parts if 'inlineData' in p), None)
    if not inline or 'data' not in inline:
        raise ValueError('Missing TTS audio payload')
    raw = base64.b64decode(inline['data'], validate=True)
    mime = inline.get('mimeType', '')
    if mime.startswith('audio/L16') or mime.startswith('audio/pcm'):
        rate = 24000
        for item in mime.split(';')[1:]:
            if item.strip().startswith('rate='):
                rate = int(item.strip().split('=')[1])
        if rate != 24000 or not raw or len(raw) % 2:
            raise ValueError('Unexpected PCM output')
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(raw)
        raw = buffer.getvalue()
    elif not mime.startswith('audio/wav'):
        raise ValueError('Unsupported TTS audio format')
    with wave.open(io.BytesIO(raw), 'rb') as wav:
        frames = wav.getnframes()
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        if not frames or channels != 1:
            raise ValueError('Invalid WAV sample')
    meta = dict(
        sampleRate=sample_rate,
        channels=channels,
        frames=frames,
        durationSeconds=round(frames / sample_rate, 3),
    )
    return raw, meta


def _pause_guidance(events: list[dict], seg_start: float, seg_end: float) -> str:
    duration = max(0.1, seg_end - seg_start)
    notes = []
    for ev in events:
        kind = ev.get('kind')
        if kind not in ('pause', 'breath', 'laugh', 'sob'):
            continue
        rel = max(0.0, ev.get('start', seg_start) - seg_start)
        ev_dur = round(max(0.05, ev.get('end', seg_start) - ev.get('start', seg_start)), 2)
        ratio = rel / duration
        pos = 'at the start' if ratio < 0.25 else ('near the end' if ratio > 0.75 else 'mid-sentence')
        if kind == 'pause':
            notes.append(f'include a brief {ev_dur}s pause {pos}')
        elif kind == 'breath':
            notes.append(f'take a natural breath {pos}')
        elif kind == 'laugh':
            notes.append(f'add a brief natural laugh {pos}')
        elif kind == 'sob':
            notes.append(f'add a brief tearful sob {pos}')
    return '; '.join(notes[:5])


def build_tts_prompt(segment: dict, performance: dict | None, age_group: str = 'unknown') -> str:
    """Build Uzbek dubbing TTS prompt with emotion, delivery, speed, and pause cues."""
    perf = performance or {}
    emotion = perf.get('emotion', 'neutral')
    delivery = [d for d in perf.get('delivery', ['normal']) if d != 'normal']
    speed = perf.get('speed', 'normal')
    intensity = perf.get('intensity', 'medium')
    instruction = (perf.get('instruction') or '').strip()
    events = perf.get('events') or []
    seg_start = float(segment.get('start', 0.0))
    seg_end = float(segment.get('end', seg_start + 1.0))
    target_dur = round(max(0.1, seg_end - seg_start), 2)

    style_parts = ['Speak clearly and naturally in Uzbek (Latin script).']
    if emotion != 'neutral' and emotion in EMOTION_HINTS:
        style_parts.append(f'Tone: {EMOTION_HINTS[emotion]}.')
    if age_group == 'child':
        style_parts.append('Use a young child-like voice.')
    elif age_group == 'senior':
        style_parts.append('Use a mature elderly voice.')
    delivery_notes = [DELIVERY_HINTS[d] for d in delivery if d in DELIVERY_HINTS and DELIVERY_HINTS[d]]
    if delivery_notes:
        style_parts.append('Delivery: ' + ', '.join(delivery_notes) + '.')
    if speed == 'slow':
        style_parts.append('Speak slowly.')
    elif speed == 'fast':
        style_parts.append('Speak briskly.')
    event_note = _pause_guidance(events, seg_start, seg_end)
    if event_note:
        style_parts.append(event_note + '.')
    if instruction:
        style_parts.append(instruction)
    style_parts.append('Read ONLY this exact Uzbek text:\n' + segment['text'].strip())
    return ' '.join(style_parts)


def _normalize_uzbek_text(text: str) -> str:
    """Normalize ASCII o'/g' to Uzbek o‘/g‘ so TTS detects Uzbek orthography reliably."""
    text = re.sub(r"\b([OoGg])['’`ʼ]", r"\1‘", text)
    text = re.sub(r"([OoGg])['’`ʼ]", r"\1‘", text)
    return text


def build_tts_payload(
    segment: dict,
    performance: dict | None,
    voice: str,
    model: str,
    age_group: str = 'unknown',
) -> tuple[dict, str]:
    """Build model-appropriate TTS request payload (3.x pure text vs 2.5 prompt) and cache key seed."""
    text = _normalize_uzbek_text(segment['text'].strip())
    if '3.' in model:
        events = (performance or {}).get('events') or []
        seg_start = float(segment.get('start', 0.0))
        seg_end = float(segment.get('end', seg_start + 1.0))
        dur = max(0.1, seg_end - seg_start)
        if any(e.get('kind') == 'pause' and (e.get('start', seg_start) - seg_start) / dur < 0.25 for e in events):
            text = '<short pause> ' + text
        prompt_seed = text
    else:
        prompt_seed = build_tts_prompt(segment, performance, age_group=age_group)

    payload = {
        'contents': [{'parts': [{'text': prompt_seed}]}],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}},
        },
    }
    return payload, prompt_seed


def resolve_voice_attributes(
    voice: str,
    assigned: dict | None,
    provider: str = 'gemini',
    is_override: bool = False,
) -> tuple[str, str, float]:
    """Return (gender, ageGroup, pitchShiftSemitones), honoring overridden voice metadata when set."""
    assigned = assigned or {}
    if is_override and voice:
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


def navoiy_request(segment, perf, voice, speaker_id, refs, assigned, *, stems=None):
    """Build identical performance input and cache identity for all synthesis paths."""
    from app.services.navoiy_tts import prepare_navoiy_text, resolve_navoiy_reference
    from app.services.pronunciation import pronunciation_text
    from app.services.speaker_detection import read_clip
    from app.services.speech_verification import verifier_identity
    from app.services.take_selection import delivery_features

    ref, seed = resolve_navoiy_reference(voice, speaker_id, refs)
    seed += 1009 * int(segment.get('takeRevision', 0))
    gender, age, _ = resolve_voice_attributes(
        voice, assigned, provider='navoiy', is_override=bool(segment.get('voiceOverride'))
    )
    text = prepare_navoiy_text(segment, perf)
    verification = verifier_identity()
    source = {}
    start, end = float(segment['start']), float(segment['end'])
    if stems and verification[0] == 'local' and end > start:
        try:
            source = delivery_features(read_clip(stems, start, end))
        except (ValueError, OSError):
            pass  # A segment outside the dialogue stem has no delivery reference.
    perf = dict(perf or {}, targetSeconds=round(end - start, 4), sourceDelivery=source,
                scriptText=segment['text'], takeRevision=segment.get('takeRevision', 0))
    config = dict(version=4, speaker=speaker_id, seed=seed, gender=gender, age=age,
                  verification=verification, maxTakes=settings.navoiy_max_takes,
                  pronunciation=pronunciation_text(text),
                  reference=hashlib.sha256(ref.read_bytes()).hexdigest(),
                  performance={k: perf.get(k) for k in ('emotion', 'delivery', 'speed', 'pace',
                                                       'targetSeconds', 'sourceDelivery')})
    key = _cache_key('navoiy-tts', voice, segment['text'], text, config, provider='navoiy')
    return dict(text=text, ref_wav=ref, perf=perf, gender=gender, age_group=age, seed=seed), key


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
    navoiy_refs = None
    if provider == 'navoiy':
        from app.services.navoiy_tts import _dialogue_stem_files, extract_speaker_references, synthesize_navoiy_segment
        from app.services.speech_verification import get_verifier, verifier_identity

        navoiy_refs = extract_speaker_references(root)
        stems = _dialogue_stem_files(root)
        get_verifier(verifier_identity())  # Fail once, before synthesis, for broken installations.
    results = []
    cached_hits = 0
    generated_count = 0
    failed_count = 0

    for index, seg in enumerate(segments):
        context.check_stop()
        context.report(int(100 * index / max(1, len(segments))))
        seg_id = seg['id']
        if not SAFE_ID.match(seg_id):
            raise ValueError(f'Unsafe segment ID: {seg_id}')
        speaker_id, voice, model = _resolve_voice(seg, assignments, default_model)
        assigned = assignments.get(speaker_id) or {}
        is_override = bool(seg.get('voiceOverride'))
        perf = emotions_by_id.get(seg_id)

        if provider == 'navoiy':
            model = 'navoiy-tts'
            voice = voice or assigned.get('voice') or 'navoiy_clone'
            request, key = navoiy_request(seg, perf, voice, speaker_id, navoiy_refs, assigned, stems=stems)
        else:
            gender, age_group, _ = resolve_voice_attributes(voice, assigned, provider='gemini', is_override=is_override)
            payload, prompt = build_tts_payload(seg, perf, voice, model, age_group=age_group)
            gen_config = payload['generationConfig']
            key = _cache_key(model, voice, seg['text'].strip(), prompt, gen_config, provider='gemini')

        wav_path = output_dir / f'{seg_id}.wav'
        prev = previous_items.get(seg_id)

        if prev and prev.get('status') == 'done' and prev.get('cacheKey') == key:
            meta = _valid_cached_wav(wav_path)
            if meta is not None:
                cached_hits += 1
                results.append({**prev, **meta, 'cached': True, 'speakerId': speaker_id,
                                'voice': voice, 'file': f'tts/{seg_id}.wav'})
                continue

        try:
            if provider == 'navoiy':
                raw_wav, meta = synthesize_navoiy_segment(**request, check_stop=context.check_stop)
            else:
                response = context.generate(root, model, payload)
                raw_wav, meta = decode_tts_audio(response)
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

    _write_manifest(output_dir, dict(provider=provider, model=default_model, segments=results))
    if failed_count:
        raise ValueError(f'{failed_count} ta segment uchun TTS audio generatsiyasi yakunlanmadi')

    total_duration = round(sum(item.get('durationSeconds', 0.0) for item in results), 3)
    return dict(
        file='tts/manifest.json',
        segmentCount=len(results),
        generatedCount=generated_count,
        cachedCount=cached_hits,
        failedCount=failed_count,
        totalDurationSeconds=total_duration,
    )
