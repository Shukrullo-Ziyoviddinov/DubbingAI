"""Navoiy TTS (open-source CosyVoice2 Uzbek) synthesis and speaker-reference service."""
from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.navoiy_runtime import load_navoiy_tts
from app.services.speaker_detection import read_clip

NAVOIY_SAMPLE_RATE = 24000
REF_SAMPLE_RATE = 16000


def normalize_uzbek_text(text: str) -> str:
    """Normalize Uzbek apostrophes and clean stage cues for Navoiy TTS."""
    text = re.sub(r"\s*\[[^\]]+\]\s*", " ", text)
    try:
        import sys
        from app.core.config import ROOT, settings

        model_dir = str((ROOT / settings.navoiy_model_dir).resolve())
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        from uztts.normalize import normalize  # type: ignore

        text = str(normalize(text, mode='infer'))
    except Exception:
        pass
    text = re.sub(r"([oOgG])[\'’`ʼʻ]", r"\1‘", text)
    text = re.sub(r"[\'’`ʼʻ]", "’", text)
    return re.sub(r"\s+", " ", text).strip()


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


def extract_speaker_references(root: Path, speakers: list[dict] | None = None) -> dict[str, Path]:
    """Extract per-speaker clean reference clips (16 kHz mono WAV) for zero-shot cloning."""
    if speakers is None:
        speakers_path = root / 'transcripts' / 'speakers.json'
        if speakers_path.is_file():
            speakers = json.loads(speakers_path.read_text(encoding='utf-8')).get('speakers', [])
        else:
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

        ref = sp.get('reference') or {}
        start = float(ref.get('start', 0.0) or 0.0)
        end = float(ref.get('end', start + 3.0) or (start + 3.0))
        if end - start < 0.8:
            end = start + 3.0
        clip_16k = read_clip(stem_files, start, min(end, start + 5.0))
        if len(clip_16k) < int(0.5 * REF_SAMPLE_RATE):
            clip_16k = read_clip(stem_files, 0.0, 3.0)
        tmp = out_path.with_suffix('.tmp')
        tmp.write_bytes(_write_mono_wav_bytes(clip_16k, REF_SAMPLE_RATE))
        tmp.replace(out_path)
        refs[sp_id] = out_path

    default_ref = refs_dir / 'default.wav'
    if not default_ref.is_file() or default_ref.stat().st_size <= 44:
        clip_16k = read_clip(stem_files, 0.0, 3.0)
        tmp = default_ref.with_suffix('.tmp')
        tmp.write_bytes(_write_mono_wav_bytes(clip_16k, REF_SAMPLE_RATE))
        tmp.replace(default_ref)
    refs.setdefault('UNKNOWN', default_ref)
    return refs


def build_navoiy_instruction(
    perf: dict | None,
    gender: str = 'unknown',
    age_group: str = 'unknown',
) -> str:
    """Build natural delivery & speaker-age instruction for Navoiy CosyVoice2."""
    cues: list[str] = ['Speak natural Uzbek dubbing dialogue']
    if gender == 'female':
        cues.append('with a female voice')
    elif gender == 'male':
        cues.append('with a male voice')

    if age_group == 'child':
        cues.append('with a light, youthful childlike tone')
    elif age_group == 'young':
        cues.append('with a youthful tone')
    elif age_group == 'senior':
        cues.append('with a calm, mature older voice')

    if perf:
        emotion = (perf.get('emotion') or '').strip().lower()
        delivery = (perf.get('delivery') or '').strip().lower()
        pace = (perf.get('pace') or '').strip().lower()
        energy = (perf.get('energy') or '').strip().lower()
        if delivery and delivery != 'normal':
            cues.append(f'delivering it {delivery}')
        elif emotion and emotion != 'neutral':
            cues.append(f'expressing {emotion}')
        if pace in ('fast', 'slow'):
            cues.append(f'at a {pace} pace')
        if energy in ('high', 'low'):
            cues.append(f'with {energy} vocal energy')

    return ', '.join(cues) + '.<|endofprompt|>'


def _load_prompt_16k(ref_wav: Path):
    import torch

    data, sr = sf.read(str(ref_wav), dtype='float32')
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != REF_SAMPLE_RATE:
        data = _resample_audio(data, sr, REF_SAMPLE_RATE)
    return torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(0)


def synthesize_navoiy_segment(
    text: str,
    ref_wav: Path,
    perf: dict | None = None,
    gender: str = 'unknown',
    age_group: str = 'unknown',
) -> tuple[bytes, dict]:
    """Synthesize one Uzbek dubbing segment locally using Navoiy TTS (zero Gemini tokens)."""
    cleaned = normalize_uzbek_text(text)
    if not cleaned:
        raise ValueError('Empty text for Navoiy TTS synthesis')
    if not ref_wav.is_file():
        raise ValueError(f'Missing speaker reference clip: {ref_wav}')

    model = load_navoiy_tts()
    prompt_16k = _load_prompt_16k(ref_wav)
    instruction = build_navoiy_instruction(perf, gender=gender, age_group=age_group)

    if hasattr(model, 'inference_instruct2'):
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

    audio = np.concatenate(chunks, axis=-1).astype(np.float32)
    model_sr = int(getattr(model, 'sample_rate', NAVOIY_SAMPLE_RATE) or NAVOIY_SAMPLE_RATE)
    if model_sr != NAVOIY_SAMPLE_RATE:
        audio = _resample_audio(audio, model_sr, NAVOIY_SAMPLE_RATE)

    raw_wav = _write_mono_wav_bytes(audio, NAVOIY_SAMPLE_RATE)
    duration = len(audio) / float(NAVOIY_SAMPLE_RATE)
    meta = {
        'sampleRate': NAVOIY_SAMPLE_RATE,
        'channels': 1,
        'durationSeconds': round(duration, 4),
        'provider': 'navoiy',
        'instruction': instruction,
    }
    return raw_wav, meta
