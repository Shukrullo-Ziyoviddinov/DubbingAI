"""Navoiy TTS (open-source CosyVoice2 Uzbek) synthesis and speaker-reference service."""
from __future__ import annotations

import io
import json
import random
import re
import subprocess
import uuid
import wave
import zlib
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.config import ROOT, settings
from app.services.navoiy_runtime import load_navoiy_tts
from app.services.speaker_detection import read_clip

NAVOIY_SAMPLE_RATE = 24000
REF_SAMPLE_RATE = 16000

NAVOIY_VOICE_PROFILES: dict[str, dict] = {
    'navoiy_clone': {
        'label': 'Asl qahramon ovozi (Klon)',
        'gender': 'unknown',
        'ageGroup': 'unknown',
        'demo': None,
        'seed': None,
        'pitchShiftSemitones': 0.0,
    },
    'navoiy_male_young': {
        'label': 'Erkak diktor (tiniq, mayin)',
        'gender': 'male',
        'ageGroup': 'young',
        'demo': 'male_announcer.wav',
        'seed': 1986,
        'pitchShiftSemitones': 0.0,
    },
    'navoiy_female_young': {
        'label': 'Ayol (yosh, iliq)',
        'gender': 'female',
        'ageGroup': 'young',
        'demo': 'warm_agent.wav',
        'seed': 2026,
        'pitchShiftSemitones': 2.5,
    },
    'navoiy_female_mature': {
        'label': 'Ayol (katta, bosiq)',
        'gender': 'female',
        'ageGroup': 'adult',
        'demo': 'calm_intro.wav',
        'seed': 2028,
        'pitchShiftSemitones': 1.8,
    },
    'navoiy_child': {
        'label': 'Bola (10 yoshgacha)',
        'gender': 'unknown',
        'ageGroup': 'child',
        'demo': 'happy.wav',
        'seed': 42,
        'pitchShiftSemitones': 3.5,
    },
}


_VALID_EMOTION_TAGS = (
    'xotirjam', 'xursand', "g'amgin", 'jahldor', "qo'rqqan",
    'hayratda', 'pichirlab', 'mehribon', 'charchagan', 'kinoyali',
)
_TAG_PATTERN = re.compile(
    r'\[(' + '|'.join(re.escape(t) for t in _VALID_EMOTION_TAGS) + r')\](.*?)\[/\1\]',
    re.DOTALL | re.IGNORECASE,
)


def normalize_uzbek_text(text: str) -> str:
    """Normalize Uzbek text for Navoiy TTS using straight apostrophe (U+0027) matching training corpus."""
    # Preserve CosyVoice2 special tokens [laughter] and [breath]; strip any other bracketed tags.
    text = re.sub(r'\s*\[(?!laughter\]|breath\])[^\]]+\]\s*', ' ', text, flags=re.IGNORECASE)
    try:
        import sys

        model_dir = str((ROOT / settings.navoiy_model_dir).resolve())
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        from uztts.normalize import normalize  # type: ignore

        cleaned = re.sub(r"\s+", " ", str(normalize(text, mode='infer'))).strip()
    except Exception:
        text = re.sub(r"[‘’`ʼʻ]", "'", text)
        cleaned = re.sub(r"\s+", " ", text).strip()
    # Join Uzbek hyphenated particles (-da, -ku, -chi, -yu, -ya, -a, -ey) so CosyVoice2
    # does not treat the hyphen as a pause/break and detach the final syllable.
    return re.sub(
        r"(?<=[a-zA-Z'])-(da|ku|chi|yu|ya|a|ey)(?=$|[\s,.!?…\"'])",
        r"\1",
        cleaned,
        flags=re.IGNORECASE,
    )


def parse_navoiy_emotion_spans(text: str) -> list[tuple[str, str | None]]:
    """Split annotated Uzbek text into [(sub_text, emotion_tag_or_None), ...], merging tiny fragments."""
    raw_spans: list[tuple[str, str | None]] = []
    pos = 0
    for m in _TAG_PATTERN.finditer(text):
        if m.start() > pos:
            plain = text[pos:m.start()].strip()
            if plain:
                raw_spans.append((plain, None))
        inner = m.group(2).strip()
        if inner:
            raw_spans.append((inner, m.group(1).lower()))
        pos = m.end()
    if pos < len(text):
        tail = text[pos:].strip()
        if tail:
            raw_spans.append((tail, None))
    if not raw_spans:
        return [(text.strip(), None)] if text.strip() else []

    merged: list[tuple[str, str | None]] = []
    for sub, emo in raw_spans:
        prev_ends_sentence = bool(merged and re.search(r'[.!?…]\s*$', merged[-1][0]))
        if merged and (
            len(sub.split()) < 2
            or merged[-1][1] == emo
            or (not prev_ends_sentence and len(sub.split()) < 4)
        ):
            prev_sub, prev_emo = merged[-1]
            merged[-1] = (f'{prev_sub} {sub}'.strip(), prev_emo or emo)
        else:
            merged.append((sub, emo))
    return merged


def _dialogue_stem_files(root: Path) -> list[tuple[Path, float, float]]:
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


def _write_mono_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype('<i2')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)
    import librosa

    return librosa.resample(np.asarray(samples, dtype=np.float32), orig_sr=src_sr, target_sr=dst_sr)


def _denoise_audio_array(
    samples: np.ndarray,
    sr: int,
) -> np.ndarray:
    """Remove only sub-bass DC/rumble (<70 Hz) without muffling speech consonants."""
    arr = np.asarray(samples, dtype=np.float32)
    if len(arr) < int(0.1 * sr):
        return arr
    try:
        in_wav = _write_mono_wav_bytes(arr, sr)
        proc = subprocess.run(
            [
                settings.ffmpeg_path, '-y', '-v', 'error',
                '-f', 'wav', '-i', 'pipe:0',
                '-af', 'highpass=f=70',
                '-ac', '1', '-ar', str(sr), '-c:a', 'pcm_s16le',
                '-f', 'wav', 'pipe:1',
            ],
            input=in_wav,
            check=True,
            capture_output=True,
            timeout=30,
        )
        cleaned, _ = sf.read(io.BytesIO(proc.stdout), dtype='float32')
        if cleaned.ndim > 1:
            cleaned = np.mean(cleaned, axis=1)
        return cleaned
    except Exception:
        return arr


def _trim_silence(samples: np.ndarray, sr: int, threshold: float = 0.012) -> np.ndarray:
    if len(samples) < int(0.5 * sr):
        return samples
    win = max(1, int(0.02 * sr))
    energy = np.convolve(np.abs(samples), np.ones(win, dtype=np.float32) / win, mode='same')
    active = np.where(energy > threshold)[0]
    if len(active) == 0:
        return samples
    pad = int(0.08 * sr)
    start = max(0, int(active[0]) - pad)
    end = min(len(samples), int(active[-1]) + pad)
    trimmed = samples[start:end]
    return trimmed if len(trimmed) >= int(0.8 * sr) else samples


def _best_speaker_span(sp: dict, turns: list[dict]) -> tuple[float, float]:
    sp_id = sp.get('id')
    candidates = [
        (float(t['start']), float(t['end']))
        for t in turns
        if t.get('speakerId') == sp_id and not t.get('uncertain') and float(t.get('end', 0)) > float(t.get('start', 0))
    ]
    if candidates:
        best_start, best_end = max(candidates, key=lambda span: span[1] - span[0])
        if best_end - best_start >= 1.8:
            return best_start, min(best_end, best_start + 5.0)
    ref = sp.get('reference') or {}
    start = float(ref.get('start', 0.0) or 0.0)
    end = float(ref.get('end', start + 3.0) or (start + 3.0))
    if end - start < 1.5:
        end = start + 3.0
    return start, min(end, start + 5.0)


def extract_speaker_references(root: Path, speakers: list[dict] | None = None) -> dict[str, Path]:
    """Extract per-speaker clean reference clips (16 kHz mono WAV) for zero-shot cloning."""
    turns: list[dict] = []
    speakers_path = root / 'transcripts' / 'speakers.json'
    if speakers_path.is_file():
        sp_data = json.loads(speakers_path.read_text(encoding='utf-8'))
        turns = sp_data.get('turns', [])
        if speakers is None:
            speakers = sp_data.get('speakers', [])
    elif speakers is None:
        speakers = []

    stem_files = _dialogue_stem_files(root)
    if not stem_files:
        raise ValueError('No dialogue stem files available for Navoiy TTS speaker cloning')

    refs_dir = root / 'tts' / 'refs'
    refs_dir.mkdir(parents=True, exist_ok=True)
    if refs_dir.resolve() != refs_dir or refs_dir.is_junction():
        raise ValueError('Invalid Navoiy reference directory')

    refs: dict[str, Path] = {}
    for sp in speakers:
        sp_id = sp.get('id')
        if not sp_id:
            continue
        out_path = refs_dir / f'{sp_id}.wav'
        if out_path.is_file() and out_path.stat().st_size > 44:
            refs[sp_id] = out_path
            continue

        start, end = _best_speaker_span(sp, turns)
        clip_16k = _trim_silence(read_clip(stem_files, start, end), REF_SAMPLE_RATE)
        if len(clip_16k) < int(0.5 * REF_SAMPLE_RATE):
            clip_16k = _trim_silence(read_clip(stem_files, 0.0, 3.0), REF_SAMPLE_RATE)
        tmp = out_path.with_suffix('.tmp')
        tmp.write_bytes(_write_mono_wav_bytes(clip_16k, REF_SAMPLE_RATE))
        tmp.replace(out_path)
        refs[sp_id] = out_path

    default_ref = refs_dir / 'default.wav'
    if not default_ref.is_file() or default_ref.stat().st_size <= 44:
        clip_16k = _trim_silence(read_clip(stem_files, 0.0, 3.0), REF_SAMPLE_RATE)
        tmp = default_ref.with_suffix('.tmp')
        tmp.write_bytes(_write_mono_wav_bytes(clip_16k, REF_SAMPLE_RATE))
        tmp.replace(default_ref)
    refs.setdefault('UNKNOWN', default_ref)
    return refs


def _custom_voices_dir() -> Path:
    d = (ROOT / settings.navoiy_model_dir / 'custom_voices').resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _custom_manifest_path() -> Path:
    return _custom_voices_dir() / 'voices.json'


def list_custom_navoiy_voices() -> list[dict]:
    manifest = _custom_manifest_path()
    if not manifest.is_file():
        return []
    try:
        items = json.loads(manifest.read_text(encoding='utf-8'))
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _write_custom_manifest(items: list[dict]) -> None:
    manifest = _custom_manifest_path()
    tmp = manifest.with_suffix('.tmp')
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(manifest)


def _voice_settings_path() -> Path:
    return _custom_voices_dir() / 'voice_settings.json'


def get_enabled_navoiy_voices(known_ids: set[str] | None = None) -> list[str]:
    """Return enabled Navoiy voice IDs; defaults to all studio + custom voices (excluding navoiy_clone)."""
    path = _voice_settings_path()
    if known_ids is None:
        known_ids = set(NAVOIY_VOICE_PROFILES.keys()) | {
            it['id'] for it in list_custom_navoiy_voices() if it.get('id')
        }
    if not path.is_file():
        return [vid for vid in known_ids if vid != 'navoiy_clone']
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        raw = data.get('enabled') if isinstance(data, dict) else None
        if not isinstance(raw, list):
            return [vid for vid in known_ids if vid != 'navoiy_clone']
        return [str(v) for v in raw if str(v) in known_ids]
    except Exception:
        return [vid for vid in known_ids if vid != 'navoiy_clone']


def set_enabled_navoiy_voices(voice_ids: list[str]) -> list[str]:
    """Persist enabled Navoiy voice IDs to voice_settings.json."""
    known = set(NAVOIY_VOICE_PROFILES.keys()) | {
        it['id'] for it in list_custom_navoiy_voices() if it.get('id')
    }
    cleaned: list[str] = []
    seen: set[str] = set()
    for vid in voice_ids:
        s = str(vid).strip()
        if s in known and s not in seen:
            cleaned.append(s)
            seen.add(s)
    path = _voice_settings_path()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(
        json.dumps({'enabled': cleaned, 'updatedAt': datetime.now(UTC).isoformat()}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    tmp.replace(path)
    return cleaned


def all_navoiy_voices() -> dict[str, dict]:
    merged = {k: dict(v) for k, v in NAVOIY_VOICE_PROFILES.items()}
    for item in list_custom_navoiy_voices():
        vid = item.get('id')
        if not vid:
            continue
        merged[vid] = {
            'label': item.get('label', vid),
            'gender': item.get('gender', 'unknown'),
            'ageGroup': item.get('ageGroup', 'unknown'),
            'customFile': item.get('file'),
            'seed': int(item.get('seed', 1986)),
            'pitchShiftSemitones': float(item.get('pitchShiftSemitones', 0.0)),
            'isCustom': True,
            'durationSeconds': item.get('durationSeconds', 0.0),
        }
    enabled_set = set(get_enabled_navoiy_voices(set(merged.keys())))
    for vid, info in merged.items():
        info['enabled'] = vid in enabled_set
        info['hasAudio'] = bool(info.get('customFile') or info.get('demo'))
    return merged


def custom_voice_audio_path(voice_id: str) -> Path | None:
    if not re.fullmatch(r'custom_[a-f0-9]{8,16}', voice_id or ''):
        return None
    for item in list_custom_navoiy_voices():
        if item.get('id') == voice_id and item.get('file'):
            p = (_custom_voices_dir() / item['file']).resolve()
            if p.is_file() and p.is_relative_to(_custom_voices_dir()):
                return p
    return None


def navoiy_voice_audio_path(voice_id: str) -> Path | None:
    """Resolve playable WAV path for either a custom uploaded voice or built-in studio demo voice."""
    custom = custom_voice_audio_path(voice_id)
    if custom:
        return custom
    profile = NAVOIY_VOICE_PROFILES.get(voice_id or '')
    if profile and profile.get('demo'):
        demo_dir = (ROOT / settings.navoiy_model_dir / 'demo').resolve()
        p = (demo_dir / profile['demo']).resolve()
        if p.is_file() and p.is_relative_to(demo_dir):
            return p
    return None


def save_custom_navoiy_voice(
    name: str,
    gender: str,
    age_group: str,
    raw_bytes: bytes,
    suffix: str = '.wav',
) -> dict:
    """Convert uploaded audio to clean 16 kHz mono WAV and register it as a Navoiy voice."""
    clean_name = re.sub(r'\s+', ' ', name).strip()
    if len(clean_name) < 2 or len(clean_name) > 80:
        raise ValueError('Ovoz nomi 2–80 ta belgi bo‘lishi kerak')
    if gender not in ('male', 'female', 'unknown'):
        raise ValueError('Noto‘g‘ri jins qiymati')
    if age_group not in ('child', 'young', 'adult', 'senior', 'unknown'):
        raise ValueError('Noto‘g‘ri yosh toifasi')
    if not raw_bytes or len(raw_bytes) > 25 * 1024 * 1024:
        raise ValueError('Audio fayl bo‘sh yoki 25 MB dan katta')

    safe_ext = suffix.lower() if suffix.lower() in ('.wav', '.mp3', '.m4a', '.ogg', '.flac', '.webm', '.aac') else '.bin'
    voices_dir = _custom_voices_dir()
    voice_id = 'custom_' + uuid.uuid4().hex[:10]
    tmp_in = voices_dir / f'{voice_id}.in{safe_ext}'
    tmp_wav = voices_dir / f'{voice_id}.conv.wav'
    final_wav = voices_dir / f'{voice_id}.wav'

    try:
        tmp_in.write_bytes(raw_bytes)
        subprocess.run(
            [
                settings.ffmpeg_path, '-y', '-v', 'error',
                '-i', str(tmp_in),
                '-vn', '-ac', '1', '-ar', str(REF_SAMPLE_RATE),
                '-t', '15', '-c:a', 'pcm_s16le',
                str(tmp_wav),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        samples, sr = sf.read(str(tmp_wav), dtype='float32')
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        samples = _denoise_audio_array(samples, sr)
        trimmed = _trim_silence(samples, sr)
        if len(trimmed) < int(1.5 * sr):
            raise ValueError('Audio kamida 1.5 soniya aniq nutq bo‘lishi kerak')
        if len(trimmed) > int(12.0 * sr):
            trimmed = trimmed[:int(12.0 * sr)]
        peak = float(np.max(np.abs(trimmed)))
        if peak > 1e-5:
            trimmed = trimmed / peak * 0.85

        final_tmp = final_wav.with_suffix('.tmp')
        final_tmp.write_bytes(_write_mono_wav_bytes(trimmed, REF_SAMPLE_RATE))
        final_tmp.replace(final_wav)
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)

    entry = {
        'id': voice_id,
        'label': clean_name,
        'gender': gender,
        'ageGroup': age_group,
        'file': final_wav.name,
        'seed': 1986 + (zlib.crc32(voice_id.encode('utf-8')) % 10000),
        'pitchShiftSemitones': 2.5 if age_group == 'child' else 0.0,
        'durationSeconds': round(len(trimmed) / float(REF_SAMPLE_RATE), 2),
        'createdAt': datetime.now(UTC).isoformat(),
    }
    items = list_custom_navoiy_voices()
    items.append(entry)
    _write_custom_manifest(items)
    if _voice_settings_path().is_file():
        enabled = get_enabled_navoiy_voices()
        if voice_id not in enabled:
            set_enabled_navoiy_voices([*enabled, voice_id])
    return entry


def delete_custom_navoiy_voice(voice_id: str) -> bool:
    items = list_custom_navoiy_voices()
    kept = [it for it in items if it.get('id') != voice_id]
    if len(kept) == len(items):
        return False
    for it in items:
        if it.get('id') == voice_id and it.get('file'):
            p = (_custom_voices_dir() / it['file']).resolve()
            if p.is_relative_to(_custom_voices_dir()):
                p.unlink(missing_ok=True)
    _write_custom_manifest(kept)
    if _voice_settings_path().is_file():
        enabled = [v for v in get_enabled_navoiy_voices() if v != voice_id]
        set_enabled_navoiy_voices(enabled)
    return True


def resolve_navoiy_reference(voice: str, speaker_id: str, refs: dict[str, Path]) -> tuple[Path, int]:
    """Resolve reference WAV path and deterministic seed for a voice/speaker."""
    profile = all_navoiy_voices().get(voice)
    if profile and profile.get('customFile'):
        custom_path = (_custom_voices_dir() / profile['customFile']).resolve()
        if custom_path.is_file():
            return custom_path, int(profile['seed'])
    if profile and profile.get('demo'):
        demo_path = (ROOT / settings.navoiy_model_dir / 'demo' / profile['demo']).resolve()
        if demo_path.is_file():
            return demo_path, int(profile['seed'])
    ref_wav = refs.get(speaker_id) or refs.get('UNKNOWN')
    seed = 1986 + (zlib.crc32(speaker_id.encode('utf-8')) % 10000)
    return ref_wav, seed


@lru_cache(maxsize=1)
def _load_emotion_presets() -> dict[str, str]:
    path = (ROOT / settings.navoiy_model_dir / 'emotions_40h.json').resolve()
    if not path.is_file():
        return {}
    try:
        entries = json.loads(path.read_text(encoding='utf-8'))
        lookup: dict[str, str] = {}
        for entry in entries:
            instruct = str(entry.get('instruct', '')).strip()
            if not instruct:
                continue
            if entry.get('uz'):
                lookup[str(entry['uz']).lower()] = instruct
            for tag in str(entry.get('tag', '')).replace('[', ' ').replace(']', ' ').split():
                lookup[tag.lower()] = instruct
        return lookup
    except Exception:
        return {}


def build_navoiy_instruction(
    perf: dict | None,
    gender: str = 'unknown',
    age_group: str = 'unknown',
) -> str:
    """Build Navoiy CosyVoice2 instruction aligned with emotions_40h.json templates."""
    presets = _load_emotion_presets()
    base_instruct = presets.get('calm', 'Speak in a calm, steady, neutral voice with even pacing and relaxed intonation.')

    if perf:
        def _as_text(val) -> str:
            if isinstance(val, list):
                return ', '.join(str(x).strip().lower() for x in val if str(x).strip())
            return str(val or '').strip().lower()

        emotion = _as_text(perf.get('emotion'))
        delivery = _as_text(perf.get('delivery'))
        pace = _as_text(perf.get('pace'))

        alias_map = {
            'whispering': 'whispers',
            'whisper': 'whispers',
            'shouting': 'angry',
            'angry': 'angry',
            'happy': 'happy',
            'excited': 'excited',
            'sad': 'sad',
            'crying': 'sad',
            'surprised': 'surprised',
            'fearful': 'scared',
            'scared': 'scared',
            'nervous': 'nervous',
            'warm': 'warm',
            'gentle': 'gentle',
            'tired': 'tired',
            'sighs': 'tired',
            'sarcasm': 'sarcastic',
            'sarcastic': 'sarcastic',
            'mocking': 'sarcastic',
        }
        matched = False
        for token in (delivery, emotion):
            for part in [p.strip() for p in token.split(',') if p.strip()]:
                mapped = alias_map.get(part, part)
                if mapped in presets:
                    base_instruct = presets[mapped]
                    matched = True
                    break
            if matched:
                break

    if 'slow pacing' in base_instruct:
        pace_val = str((perf or {}).get('pace') or '').strip().lower()
        if pace_val != 'slow':
            base_instruct = base_instruct.replace('smooth slow pacing', 'natural conversational pacing').replace('slow pacing', 'natural pacing')

    return base_instruct.strip() + '<|endofprompt|>'


def _load_prompt_16k_cached(resolved_path: str, mtime_ns: int, size: int):
    import torch

    data, sr = sf.read(resolved_path, dtype='float32')
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != REF_SAMPLE_RATE:
        data = _resample_audio(data, sr, REF_SAMPLE_RATE)
    # Keep prompt concise (max 5s active speech) without muffling filters.
    max_samples = REF_SAMPLE_RATE * 5
    if len(data) > max_samples:
        data = _trim_silence(data[:max_samples], REF_SAMPLE_RATE)
    return torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(0)


_load_prompt_16k_lru = None


def _load_prompt_16k(ref_wav: Path):
    global _load_prompt_16k_lru
    if _load_prompt_16k_lru is None:
        from functools import lru_cache
        _load_prompt_16k_lru = lru_cache(maxsize=32)(_load_prompt_16k_cached)
    resolved = ref_wav.resolve()
    st = resolved.stat()
    return _load_prompt_16k_lru(str(resolved), st.st_mtime_ns, st.st_size)


def _synthesize_single_span(
    model,
    cleaned: str,
    instruction: str,
    prompt_16k,
    speed: float,
) -> np.ndarray:
    import torch

    with torch.inference_mode():
        if hasattr(model, 'inference_instruct2'):
            try:
                outputs = model.inference_instruct2(
                    cleaned, instruction, prompt_16k, stream=False, speed=speed, text_frontend=False
                )
            except TypeError:
                outputs = model.inference_instruct2(cleaned, instruction, prompt_16k, stream=False)
        else:
            outputs = model.inference_zero_shot(cleaned, '', prompt_16k, stream=False)

    chunks = []
    for item in outputs:
        speech = item.get('tts_speech') if isinstance(item, dict) else item
        if speech is not None:
            chunks.append(speech.squeeze().detach().cpu().numpy())
    if not chunks:
        raise RuntimeError('Navoiy TTS returned empty audio output')
    return np.concatenate(chunks, axis=-1).astype(np.float32)


def _concat_with_crossfade(parts: list[np.ndarray], sample_rate: int, fade_ms: int = 20) -> np.ndarray:
    if len(parts) == 1:
        return parts[0]
    gap = np.zeros(int(sample_rate * 0.05), dtype=np.float32)
    fade_samples = int(sample_rate * fade_ms / 1000)
    smoothed: list[np.ndarray] = []
    for idx, part in enumerate(parts):
        arr = np.asarray(part, dtype=np.float32).copy()
        n = min(fade_samples, len(arr) // 4)
        if n > 0:
            arr[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
            arr[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
        if idx > 0:
            smoothed.append(gap)
        smoothed.append(arr)
    return np.concatenate(smoothed, axis=-1)


def synthesize_navoiy_segment(
    text: str,
    ref_wav: Path,
    perf: dict | None = None,
    gender: str = 'unknown',
    age_group: str = 'unknown',
    seed: int = 1986,
) -> tuple[bytes, dict]:
    """Synthesize one Uzbek dubbing segment locally using Navoiy TTS (zero Gemini tokens)."""
    import torch

    spans = parse_navoiy_emotion_spans(text)
    if not spans:
        raise ValueError('Empty text for Navoiy TTS synthesis')
    distinct_emotions = {emo for _, emo in spans if emo}
    has_sentence_break = any(re.search(r'[.!?…]\s*$', sub) for sub, _ in spans[:-1])
    if len(spans) > 1 and (not has_sentence_break or len(distinct_emotions) <= 1):
        primary_emo = next((emo for _, emo in spans if emo), None)
        spans = [(' '.join(sub for sub, _ in spans if sub).strip(), primary_emo)]
    if not ref_wav.is_file():
        raise ValueError(f'Missing speaker reference clip: {ref_wav}')

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = load_navoiy_tts()
    prompt_16k = _load_prompt_16k(ref_wav)
    speed = 1.0
    if perf:
        pace = str(perf.get('pace') or '').strip().lower()
        if pace == 'fast':
            speed = 1.04
        elif pace == 'slow':
            speed = 0.92

    span_audios: list[np.ndarray] = []
    used_instructions: list[str] = []
    for sub_text, span_emo in spans:
        cleaned = normalize_uzbek_text(sub_text)
        if not cleaned:
            continue
        if cleaned[-1] not in '.!?…':
            cleaned += '.'
        span_perf = {**(perf or {}), 'emotion': span_emo} if span_emo else perf
        instruction = build_navoiy_instruction(span_perf, gender=gender, age_group=age_group)
        used_instructions.append(instruction)
        span_audios.append(_synthesize_single_span(model, cleaned, instruction, prompt_16k, speed))

    if not span_audios:
        raise ValueError('Empty text for Navoiy TTS synthesis')

    model_sr = int(getattr(model, 'sample_rate', NAVOIY_SAMPLE_RATE) or NAVOIY_SAMPLE_RATE)
    audio = _concat_with_crossfade(span_audios, model_sr)
    if model_sr != NAVOIY_SAMPLE_RATE:
        audio = _resample_audio(audio, model_sr, NAVOIY_SAMPLE_RATE)
    fade = min(int(0.005 * NAVOIY_SAMPLE_RATE), len(audio) // 4)
    if fade > 0:
        audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    raw_wav = _write_mono_wav_bytes(audio, NAVOIY_SAMPLE_RATE)
    duration = len(audio) / float(NAVOIY_SAMPLE_RATE)
    meta = {
        'sampleRate': NAVOIY_SAMPLE_RATE,
        'channels': 1,
        'durationSeconds': round(duration, 4),
        'provider': 'navoiy',
        'instruction': used_instructions[0],
        'spanCount': len(span_audios),
    }
    return raw_wav, meta
