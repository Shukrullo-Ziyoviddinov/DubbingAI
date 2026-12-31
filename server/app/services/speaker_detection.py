"""Gemini diarization with job-local reference voices and explicit uncertainty."""
import base64
import io
import json
from functools import lru_cache
from math import gcd
from typing import Literal

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pydantic import BaseModel, Field, ConfigDict
from app.core.config import ROOT, settings
from app.services.gemini_client import response_schema


class Voice(BaseModel):
    model_config = ConfigDict(extra='forbid')
    label: str = Field(min_length=1,max_length=60)
    description: str = Field(max_length=500)
    gender: Literal['female','male','unknown'] = 'unknown'
    ageGroup: Literal['child','young','adult','senior','unknown'] = 'unknown'


class Turn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    start: float = Field(ge=0,allow_inf_nan=False)
    end: float = Field(gt=0,allow_inf_nan=False)
    label: str
    uncertain: bool


class Diarization(BaseModel):
    model_config = ConfigDict(extra='forbid')
    voices: list[Voice] = Field(max_length=30)
    turns: list[Turn] = Field(max_length=500)


def audio_part(samples):
    stream=io.BytesIO()
    sf.write(stream,samples,16000,format='WAV',subtype='PCM_16')
    return {'inlineData':{'mimeType':'audio/wav','data':base64.b64encode(stream.getvalue()).decode()}}


def read_clip(files,start,end):
    blocks=[]
    for path,offset,duration in files:
        a,b=max(start,offset),min(end,offset+duration)
        if b<=a:
            continue
        with sf.SoundFile(path) as audio:
            first=round((a-offset)*audio.samplerate)
            audio.seek(first)
            data=audio.read(round((b-a)*audio.samplerate),dtype='float32',always_2d=True).mean(axis=1)
            factor=gcd(16000,audio.samplerate)
            blocks.append(resample_poly(data,16000//factor,audio.samplerate//factor))
    if not blocks:
        raise ValueError('Empty voice sample')
    samples=np.concatenate(blocks)
    if not np.isfinite(samples).all():
        raise ValueError('Invalid voice sample')
    return samples


def integrate(result,registry,turns,offset,duration):
    labels=[v.label for v in result.voices]
    if len(labels)!=len(set(labels)):
        raise ValueError('Duplicate voice labels')
    declared=set(labels)|set(registry)|{'UNKNOWN'}
    mapping={key:key for key in registry}
    mapping['UNKNOWN']=None
    # Validate the entire response before mutating the registry.
    for turn in result.turns:
        if turn.end<=turn.start or turn.end>duration+2.0 or turn.label not in declared:
            raise ValueError('Invalid speaker turn')
        if turn.end>duration:
            turn.end=duration
    for voice in result.voices:
        existing_gender = (registry.get(voice.label) or {}).get('gender', 'unknown')
        gender_mismatch = (
            voice.label in registry
            and voice.gender in ('male', 'female')
            and existing_gender in ('male', 'female')
            and voice.gender != existing_gender
        )
        if (voice.label not in registry or gender_mismatch) and any(
            t.label==voice.label and not t.uncertain for t in result.turns
        ):
            identity=f'SPEAKER_{len(registry)+1:02d}'
            mapping[voice.label]=identity
            first=next(t for t in result.turns if t.label==voice.label and not t.uncertain)
            registry[identity]=dict(id=identity,name=f'Personaj {len(registry)+1}',
                gender=voice.gender,ageGroup=voice.ageGroup,
                description=voice.description,reference=dict(start=offset+first.start,end=offset+min(first.end,first.start+3)))
    for turn in result.turns:
        sid = None if turn.uncertain else mapping.get(turn.label)
        turns.append(dict(start=round(offset+turn.start,3),end=round(offset+min(duration,turn.end),3),
                          speakerId=sid,uncertain=turn.uncertain))
        if sid and sid in registry:
            cur_ref = registry[sid]['reference']
            cur_len = float(cur_ref['end']) - float(cur_ref['start'])
            new_len = min(4.0, float(turn.end) - float(turn.start))
            if new_len > cur_len and cur_len < 3.0:
                registry[sid]['reference'] = dict(
                    start=offset + float(turn.start),
                    end=offset + min(float(turn.end), float(turn.start) + 4.0),
                )


def _exclusive_turns(turns):
    """Keep only time ranges where exactly one known identity speaks."""
    events = {}
    for i, t in enumerate(turns):
        if t['end'] > t['start']:
            events.setdefault(t['start'], []).append((i, True))
            events.setdefault(t['end'], []).append((i, False))
    active = {}
    clean = []
    last = None
    for at in sorted(events):
        if active and len(set(active.values())) == 1:
            sid = next(iter(active.values()))
            if sid:
                if clean and clean[-1]['speakerId'] == sid and clean[-1]['end'] == last:
                    clean[-1]['end'] = at
                else:
                    clean.append(dict(start=last, end=at, speakerId=sid, uncertain=False))
        for i, entering in events[at]:
            if entering:
                active[i] = None if turns[i].get('uncertain') else turns[i].get('speakerId')
            else:
                active.pop(i)
        last = at
    return clean


def _collect_speaker_audio(files, turns: list[dict], speaker_id: str, max_seconds: float = 10.0) -> np.ndarray:
    spans = sorted(
        (
            (float(t['end']) - float(t['start']), float(t['start']), float(t['end']))
            for t in turns
            if t.get('speakerId') == speaker_id and not t.get('uncertain') and float(t.get('end', 0)) > float(t.get('start', 0))
        ),
        reverse=True,
    )
    chunks: list[np.ndarray] = []
    collected = 0.0
    for dur, start, end in spans:
        if collected >= max_seconds:
            break
        take_end = min(end, start + (max_seconds - collected))
        if take_end - start < 0.25:
            continue
        try:
            clip = read_clip(files, start, take_end)
            if len(clip) > 0:
                chunks.append(clip)
                collected += len(clip) / 16000.0
        except Exception:
            continue
    return np.concatenate(chunks, axis=-1).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def _estimate_f0_stats(samples: np.ndarray, sr: int = 16000) -> tuple[float | None, float | None, int]:
    if len(samples) < int(0.55 * sr):
        return None, None, 0
    try:
        import librosa

        frame_length = 2048
        hop_length = 256
        rms = librosa.feature.rms(y=samples, frame_length=frame_length, hop_length=hop_length)[0]
        if len(rms) == 0:
            return None, None, 0
        zcr = librosa.feature.zero_crossing_rate(y=samples, frame_length=frame_length, hop_length=hop_length)[0]
        f0 = librosa.yin(
            samples, fmin=50.0, fmax=350.0, sr=sr, frame_length=frame_length, hop_length=hop_length
        )
        thresh = max(0.006, float(np.percentile(rms, 90)) * 0.22)
        n = min(len(rms), len(zcr), len(f0))
        mask = (
            (rms[:n] > thresh)
            & (zcr[:n] < 0.16)
            & np.isfinite(f0[:n])
            & (f0[:n] > 52.0)
            & (f0[:n] < 335.0)
        )
        voiced = f0[:n][mask]
        if len(voiced) < 12:
            return None, None, int(len(voiced))
        return float(np.median(voiced)), float(np.percentile(voiced, 25)), int(len(voiced))
    except Exception:
        return None, None, 0


def _classify_acoustic_gender(
    med_f0: float | None,
    p25_f0: float | None,
    voiced_cnt: int,
    min_frames: int = 12,
) -> str | None:
    """Classify vocal pitch into 'male', 'female', or None (borderline 160-180 Hz)."""
    if med_f0 is None or voiced_cnt < min_frames:
        return None
    if med_f0 < 160.0 or (med_f0 < 172.0 and (p25_f0 or 999.0) < 140.0):
        return 'male'
    if med_f0 >= 178.0 and (p25_f0 or 0.0) >= 148.0:
        return 'female'
    return None


@lru_cache(maxsize=1)
def _campplus_session():
    model_path = (ROOT / settings.navoiy_base_model_dir / 'campplus.onnx').resolve()
    if not model_path.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
    except Exception:
        return None


def _extract_speaker_embedding(samples: np.ndarray, sr: int = 16000) -> np.ndarray | None:
    if len(samples) < int(0.8 * sr):
        return None
    session = _campplus_session()
    if session is None:
        return None
    try:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        wav = torch.from_numpy(np.asarray(samples[:sr * 10], dtype=np.float32)).unsqueeze(0)
        feat = kaldi.fbank(wav, num_mel_bins=80, dither=0.0, sample_frequency=float(sr))
        feat = feat - feat.mean(dim=0, keepdim=True)
        inp_name = session.get_inputs()[0].name
        emb = np.asarray(session.run(None, {inp_name: feat.unsqueeze(0).numpy()})[0], dtype=np.float32).flatten()
        norm = float(np.linalg.norm(emb))
        return (emb / norm) if norm > 1e-8 else None
    except Exception:
        return None


def refine_speakers_acoustically(files, registry: dict[str, dict], turns: list[dict], *, features=None) -> None:
    """Verify speaker genders via vocal F0 and merge duplicate cross-chunk speakers via CAMPPlus embeddings."""
    if not registry or not files:
        return
    features = {} if features is None else features
    clean = _exclusive_turns(turns)
    embeddings = {}
    for sid, info in list(registry.items()):
        # A merge can change which clips belong to a voice between passes.
        spans = tuple((t['start'], t['end']) for t in clean
                      if t.get('speakerId') == sid and not t.get('uncertain'))
        key = (sid, spans)
        if key not in features:
            audio = _collect_speaker_audio(files, clean, sid)
            features[key] = _estimate_f0_stats(audio), _extract_speaker_embedding(audio)
        (med_f0, p25_f0, voiced_cnt), emb = features[key]
        if emb is not None:
            embeddings[sid] = emb
        if info.get('ageGroup') != 'child':
            acoustic_g = _classify_acoustic_gender(med_f0, p25_f0, voiced_cnt, min_frames=12)
            if acoustic_g in ('male', 'female'):
                info['gender'] = acoustic_g

    if len(embeddings) < 2:
        return

    ordered_ids = list(registry.keys())
    remap: dict[str, str] = {}
    kept_ids: list[str] = []
    for sid in ordered_ids:
        emb = embeddings.get(sid)
        if emb is None:
            kept_ids.append(sid)
            continue
        best_target = None
        best_sim = 0.0
        g_b = registry[sid].get('gender', 'unknown')
        age_b = registry[sid].get('ageGroup', 'unknown')
        if g_b not in ('male', 'female'):
            kept_ids.append(sid)
            continue
        for target_id in kept_ids:
            t_emb = embeddings.get(target_id)
            if t_emb is None:
                continue
            g_a = registry[target_id].get('gender', 'unknown')
            age_a = registry[target_id].get('ageGroup', 'unknown')
            if g_a not in ('male', 'female') or g_a != g_b:
                continue
            if (age_a == 'child') != (age_b == 'child'):
                continue
            sim = float(np.dot(emb, t_emb))
            if sim > best_sim:
                best_sim = sim
                best_target = target_id
        if best_target and best_sim >= 0.70:
            remap[sid] = best_target
        else:
            kept_ids.append(sid)

    if remap:
        for t in turns:
            if t.get('speakerId') in remap:
                t['speakerId'] = remap[t['speakerId']]
        for dup_id in remap:
            registry.pop(dup_id, None)


class SpeakerVerifyItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    speakerId: str
    gender: Literal['female', 'male', 'unknown']
    ageGroup: Literal['child', 'young', 'adult', 'senior', 'unknown'] = 'unknown'


class SpeakerVerifyResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    speakers: list[SpeakerVerifyItem]


def _extract_frame_jpeg(video_path, timestamp: float) -> bytes | None:
    import subprocess

    try:
        proc = subprocess.run(
            [
                settings.ffmpeg_path, '-v', 'error', '-ss', f'{max(0.0, timestamp):.3f}',
                '-i', str(video_path), '-frames:v', '1',
                '-vf', 'scale=512:-2', '-q:v', '4', '-f', 'image2pipe', '-vcodec', 'mjpeg', 'pipe:1',
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
        return proc.stdout if len(proc.stdout) > 200 else None
    except Exception:
        return None


def verify_speakers_multimodal(
    video_path,
    root,
    files,
    registry: dict[str, dict],
    context,
    turns: list[dict] | None = None,
    transcript_segments: list[dict] | None = None,
) -> None:
    """Confirm each speaker's gender and ageGroup using clean vocal audio + spoken lines, protected by acoustic F0 veto."""
    if not registry or not files or not getattr(context, 'generate', None):
        return
    parts: list[dict] = [{
        'text': (
            'Determine the exact gender (female, male, unknown) and approximate ageGroup '
            '(child, young, adult, senior, unknown) of each speaker below STRICTLY from their '
            'VOICE AUDIO timbre/pitch and self-referential spoken lines. '
            'Do NOT confuse who a speaker talks ABOUT with who the speaker IS. '
            'Distinguish young boys (ageGroup=child, gender=male) from adult/young women (gender=female). '
            'Never label a baritone/tenor adult male voice as female or a female voice as male.'
        )
    }]
    audio_seconds = 0.0
    acoustic_stats: dict[str, tuple[float | None, float | None, int]] = {}
    clean = _exclusive_turns(turns or [])
    for sid, info in registry.items():
        ref = info.get('reference') or {}
        start = float(ref.get('start', 0.0))
        end = float(ref.get('end', start + 2.5))
        clip = np.zeros(0, dtype=np.float32)
        if turns:
            clip = _collect_speaker_audio(files, clean, sid, max_seconds=5.5)
            if len(clip) < int(0.6 * 16000):
                continue
        else:
            try:
                clip = read_clip(files, start, min(end, start + 4.0))
            except Exception:
                clip = np.zeros(0, dtype=np.float32)
        med_f0, p25_f0, vc = _estimate_f0_stats(clip)
        acoustic_stats[sid] = (med_f0, p25_f0, vc)

        sample_lines: list[str] = []
        if transcript_segments and turns:
            sid_intervals = [(float(t['start']), float(t['end'])) for t in clean if t.get('speakerId') == sid]
            for seg in transcript_segments:
                s_a, s_b = float(seg['start']), float(seg['end'])
                if any(min(t_b, s_b) - max(t_a, s_a) >= max(0.35, 0.6 * (s_b - s_a)) for t_a, t_b in sid_intervals):
                    sample_lines.append(str(seg.get('text', '')).strip())
                    if len(sample_lines) >= 3:
                        break
        f0_hint = f', measured_median_f0={med_f0:.1f}Hz, p25_f0={p25_f0:.1f}Hz' if med_f0 and p25_f0 else ''
        lines_hint = f' | spoken_lines={sample_lines}' if sample_lines else ''
        parts.append({
            'text': f'{sid} (draft gender={info.get("gender")}, age={info.get("ageGroup")}{f0_hint}){lines_hint}'
        })
        if len(clip) > 0:
            parts.append(audio_part(clip))
            audio_seconds += len(clip) / 16000.0

    if audio_seconds <= 0.0:
        return
    try:
        payload = {
            'contents': [{'role': 'user', 'parts': parts}],
            'generationConfig': {
                'temperature': 0,
                'responseMimeType': 'application/json',
                'responseJsonSchema': response_schema(SpeakerVerifyResult),
            },
        }
        response = context.generate(root, settings.gemini_analysis_model, payload, audio_seconds=audio_seconds)
        candidate = response.get('candidates', [{}])[0]
        if candidate.get('finishReason') != 'STOP':
            return
        text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []) if not p.get('thought'))
        parsed = SpeakerVerifyResult.model_validate_json(text)
        for item in parsed.speakers:
            if item.speakerId not in registry:
                continue
            if item.ageGroup != 'unknown':
                registry[item.speakerId]['ageGroup'] = item.ageGroup
            final_age = registry[item.speakerId].get('ageGroup', 'unknown')
            med_f0, p25_f0, vc = acoustic_stats.get(item.speakerId, (None, None, 0))
            if final_age != 'child' and med_f0 is not None and p25_f0 is not None and vc >= 20:
                if med_f0 <= 155.0 and p25_f0 <= 138.0:
                    registry[item.speakerId]['gender'] = 'male'
                    continue
                if med_f0 >= 195.0 and p25_f0 >= 168.0:
                    registry[item.speakerId]['gender'] = 'female'
                    continue
            if item.gender in ('male', 'female'):
                registry[item.speakerId]['gender'] = item.gender
    except Exception:
        return


def _split_mismatched_chunk_turns(
    files,
    registry: dict[str, dict],
    turns: list[dict],
    prev_ids: set[str],
    prev_turn_count: int,
) -> None:
    """Split turns in the latest chunk if their vocal F0 clearly contradicts the existing speaker's gender."""
    if not files or not prev_ids:
        return
    chunk_turns = turns[prev_turn_count:]
    if not chunk_turns:
        return

    by_sid: dict[str, list[dict]] = {}
    for t in chunk_turns:
        sid = t.get('speakerId')
        if sid and sid in prev_ids and not t.get('uncertain'):
            by_sid.setdefault(sid, []).append(t)

    for sid, sid_turns in by_sid.items():
        expected_gender = registry[sid].get('gender', 'unknown')
        expected_age = registry[sid].get('ageGroup', 'unknown')
        if expected_gender not in ('male', 'female') or expected_age == 'child':
            continue
        audio = _collect_speaker_audio(files, _exclusive_turns(chunk_turns), sid, max_seconds=6.0)
        med_f0, p25_f0, voiced_cnt = _estimate_f0_stats(audio)
        actual_gender = _classify_acoustic_gender(med_f0, p25_f0, voiced_cnt, min_frames=14)
        if actual_gender and actual_gender != expected_gender:
            previous = _collect_speaker_audio(files, _exclusive_turns(turns[:prev_turn_count]), sid)
            ref, cue = _extract_speaker_embedding(previous), _extract_speaker_embedding(audio)
            if ref is None or cue is None or float(np.dot(ref, cue)) >= 0.60:
                continue
            new_id = f'SPEAKER_{len(registry) + 1:02d}'
            longest = max(sid_turns, key=lambda x: float(x['end']) - float(x['start']))
            registry[new_id] = dict(
                id=new_id,
                name=f'Personaj {len(registry) + 1}',
                gender=actual_gender,
                ageGroup='young' if actual_gender == 'female' else 'adult',
                description=f'Acoustically separated {actual_gender} voice',
                reference=dict(
                    start=float(longest['start']),
                    end=min(float(longest['end']), float(longest['start']) + 3.5),
                ),
            )
            for t in sid_turns:
                t['speakerId'] = new_id


def _same_voice_across_pitch_change(files, turns, speaker_id, minority):
    """A short shout or a low aside can move F0 across the pitch threshold."""

    others = [turn for turn in turns if turn not in minority]
    ref = _extract_speaker_embedding(_collect_speaker_audio(files, others, speaker_id))
    cue = _extract_speaker_embedding(_collect_speaker_audio(files, minority, speaker_id))
    return ref is not None and cue is not None and float(np.dot(ref, cue)) >= 0.60


def _assign_segment(seg, turns, clean):
    a, b = seg['start'], seg['end']
    scores = {}
    uncertain = False
    for t in turns:
        duration = min(b, t['end']) - max(a, t['start'])
        if duration <= 0:
            continue
        sid = t.get('speakerId')
        if not sid or t.get('uncertain'):
            uncertain = True
        if sid:
            scores[sid] = scores.get(sid, 0) + duration
    exclusive = {}
    for t in clean:
        duration = min(b, t['end']) - max(a, t['start'])
        if duration > 0:
            sid = t['speakerId']
            exclusive[sid] = exclusive.get(sid, 0) + duration
    if not scores:
        nearest = min((t for t in turns if t.get('speakerId')),
                      key=lambda t: max(a - t['end'], t['start'] - b), default=None)
        if nearest and max(a - nearest['end'], nearest['start'] - b) <= 0.35:
            scores[nearest['speakerId']] = 0
        uncertain = True
    ranked = sorted(scores, key=lambda k: (exclusive.get(k, 0), scores[k]), reverse=True)
    cutoff = min(0.25, max(0.12, (b - a) * 0.1))
    ids = [k for k in ranked if scores[k] >= cutoff] or ranked[:1]
    seg['speakerIds'] = ids
    seg['speakerUncertain'] = uncertain or len(ids) != 1 or exclusive.get(ids[0], 0) < 0.5 * (b - a)


def _reassign_gender_mismatched_segments(files, registry, turns, segments):
    """Use pitch to trigger verification, never as proof of identity."""
    if not files:
        return
    clean = _exclusive_turns(turns)
    profiles = {}
    for sid in registry:
        profiles[sid] = sorted((t for t in clean if t['speakerId'] == sid
                                and t['end'] - t['start'] >= 0.4),
                               key=lambda t: t['end'] - t['start'], reverse=True)[:6]
    cache = {}
    for seg in segments:
        a, b = seg['start'], seg['end']
        ids = seg.get('speakerIds') or []
        current = ids[0] if ids else None
        info = registry.get(current, {})
        if info.get('ageGroup') == 'child' or b - a < 0.55:
            continue
        # Never identify a speaker from a simultaneous mixture.
        spans = [(max(a, t['start']), min(b, t['end'])) for t in clean
                 if t['speakerId'] == current and t['end'] > a and t['start'] < b]
        if not spans and any(t['end'] > a and t['start'] < b for t in turns):
            continue
        start, end = max(spans, key=lambda pair: pair[1] - pair[0], default=(a, b))
        try:
            clip = read_clip(files, start, min(end, start + 5.0))
        except Exception:
            continue
        med, low, count = _estimate_f0_stats(clip)
        gender = info.get('gender')
        mismatch = (med is not None and low is not None and count >= 20 and
                    ((gender == 'female' and med <= 148 and low <= 132) or
                     (gender == 'male' and med >= 202 and low >= 175)))
        if not mismatch and not seg.get('speakerUncertain') and current:
            continue
        seg['speakerUncertain'] = True
        cue = _extract_speaker_embedding(clip)
        if cue is None:
            continue
        # A one-off cluster can be a fragment of an adjacent speaker's sentence.
        # Compare the full line only for sequential, never simultaneous, turns.
        if len(ids) > 1 and not any(t['end'] <= a or t['start'] >= b for t in profiles.get(current, [])):
            local = sorted((max(a, t['start']), min(b, t['end'])) for t in turns
                           if t['end'] > a and t['start'] < b)
            if b - a <= 5 and all(x[1] <= y[0] for x, y in zip(local, local[1:])):
                try:
                    full = _extract_speaker_embedding(read_clip(files, a, b))
                except Exception:
                    full = None
                if full is not None:
                    cue = full
        scores = []
        for sid, samples in profiles.items():
            if registry[sid].get('ageGroup') == 'child' or (len(ids) > 1 and sid not in ids):
                continue
            refs = [t for t in samples if t['end'] <= a or t['start'] >= b][:4]
            if not refs:
                continue
            key = sid, tuple((t['start'], t['end']) for t in refs)
            if key not in cache:
                cache[key] = _extract_speaker_embedding(_collect_speaker_audio(files, refs, sid, max_seconds=8.0))
            if cache[key] is not None:
                scores.append((float(np.dot(cue, cache[key])), sid))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < 0.58 or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.12):
            continue
        winner = scores[0][1]
        if len(ids) > 1:
            seg['speakerIds'] = [winner] + [sid for sid in ids if sid != winner]
        else:
            seg['speakerIds'] = [winner]
            seg['speakerUncertain'] = False


def _merge_breath_groups(segments: list[dict], max_gap: float = 0.55, max_duration: float = 10.0) -> list[dict]:
    """Join a split clause, never two turns just because one of them is short."""
    if len(segments) <= 1:
        return segments
    merged: list[dict] = [dict(segments[0])]
    for cur in segments[1:]:
        prev = merged[-1]
        prev_sids = prev.get('speakerIds') or []
        cur_sids = cur.get('speakerIds') or []
        gap = float(cur['start']) - float(prev['end'])
        combined_dur = float(cur['end']) - float(prev['start'])
        prev_text = str(prev.get('text') or '').strip()
        cur_text = str(cur.get('text') or '').strip()
        same_speaker = (len(prev_sids) == 1 and prev_sids == cur_sids
                        and prev_sids[0] not in (None, '', 'UNKNOWN'))
        same_lang = prev.get('language') == cur.get('language')
        # A turn detector can assign both sides of a phone call the same ID.
        # Require positive evidence of continuation, even for that same voice.
        continuation = (prev_text and cur_text and cur_text[0].islower()
                        and (prev_text[-1].isalnum() or prev_text.endswith(',')))
        if (
            same_speaker
            and same_lang
            and 0.0 <= gap <= max_gap
            and combined_dur <= max_duration
            and len(prev_text) + len(cur_text) + 1 <= 220
            and continuation
            and not any(s.get('uncertain') or s.get('speakerUncertain') for s in (prev, cur))
        ):
            prev['end'] = cur['end']
            prev['text'] = f'{prev_text} {cur_text}'.strip()
            prev['sourceSegmentIds'] = [
                *prev.get('sourceSegmentIds', [prev['id']]), *cur.get('sourceSegmentIds', [cur['id']])
            ]
        else:
            merged.append(dict(cur))
    return merged


def _cached_pipeline_config():
    # Use one complete local snapshot. Never substitute another voice model.
    from huggingface_hub import try_to_load_from_cache
    import yaml
    config = try_to_load_from_cache('pyannote/speaker-diarization-3.1', 'config.yaml')
    if not isinstance(config, str):
        return None
    with open(config, encoding='utf-8') as stream:
        spec = yaml.safe_load(stream)
    params = spec['pipeline']['params']
    for key in ('segmentation', 'embedding'):
        weights = try_to_load_from_cache(params[key], 'pytorch_model.bin')
        if not isinstance(weights, str):
            return None
        params[key] = weights
    return spec


@lru_cache(maxsize=1)
def _load_pyannote_pipeline():
    try:
        import torch
        from pyannote.audio import Pipeline

        token = settings.hf_token.get_secret_value() or None
        try:
            spec = _cached_pipeline_config()
            pipe = Pipeline.from_pretrained(spec) if spec else None
        except Exception:
            pipe = None
        if pipe is None:
            pipe = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', token=token)
        device = torch.device('cuda' if settings.audio_device != 'cpu' and torch.cuda.is_available() else 'cpu')
        pipe.to(device)
        try:
            params = pipe.parameters(instantiated=True)
            clustering = dict(params.get('clustering') or {})
            clustering['threshold'] = 0.82
            clustering['min_cluster_size'] = 4
            pipe.instantiate({**params, 'clustering': clustering})
        except Exception:
            pass
        return pipe
    except Exception:
        return None


def _diarize_with_pyannote(files) -> tuple[dict[str, dict], list[dict]] | None:
    """Run local GPU/CPU pyannote.audio 3.1 diarization across the full dialogue stems."""
    if not files:
        return None
    pipe = _load_pyannote_pipeline()
    if pipe is None:
        return None
    try:
        registry: dict[str, dict] = {}
        turns: list[dict] = []
        label_map: dict[str, str] = {}
        longest_by_sid: dict[str, tuple[float, float, float]] = {}

        for stem_path, offset, _dur in files:
            out = pipe(str(stem_path))
            ann = getattr(out, 'speaker_diarization', out)
            for seg, _, raw_label in ann.itertracks(yield_label=True):
                t_start = round(offset + float(seg.start), 3)
                t_end = round(offset + float(seg.end), 3)
                if t_end - t_start < 0.12:
                    continue
                key = f'{offset}:{raw_label}' if len(files) > 1 else str(raw_label)
                if key not in label_map:
                    sid = f'SPEAKER_{len(registry) + 1:02d}'
                    label_map[key] = sid
                    registry[sid] = dict(
                        id=sid,
                        name=f'Personaj {len(registry) + 1}',
                        gender='unknown',
                        ageGroup='unknown',
                        description='Pyannote 3.1 clustered speaker',
                        reference=dict(start=t_start, end=min(t_end, t_start + 3.5)),
                    )
                    longest_by_sid[sid] = (t_end - t_start, t_start, t_end)
                sid = label_map[key]
                dur_t = t_end - t_start
                if dur_t > longest_by_sid[sid][0]:
                    longest_by_sid[sid] = (dur_t, t_start, t_end)
                    registry[sid]['reference'] = dict(start=t_start, end=min(t_end, t_start + 3.5))
                turns.append(dict(start=t_start, end=t_end, speakerId=sid, uncertain=False))

        return (registry, turns) if turns else None
    except Exception:
        return None


def _prepare_local(files):
    from time import perf_counter
    started = perf_counter()
    features = {}
    py_res = _diarize_with_pyannote(files)
    if py_res is not None:
        registry,turns = py_res
        # Split any pyannote cluster that accidentally mixed clearly male (<142 Hz) and female (>195 Hz) turns.
        isolated = {(t['speakerId'], t['start'], t['end']) for t in _exclusive_turns(turns)}
        for sid in list(registry.keys()):
            sid_turns = [t for t in turns if t.get('speakerId') == sid and t['end'] - t['start'] >= 0.7
                         and (sid, t['start'], t['end']) in isolated]
            if len(sid_turns) < 2:
                continue
            male_turns, female_turns = [], []
            for t in sid_turns:
                clip = read_clip(files, float(t['start']), min(float(t['end']), float(t['start']) + 5.0))
                med_f0, p25_f0, vc = _estimate_f0_stats(clip)
                turn_g = _classify_acoustic_gender(med_f0, p25_f0, vc, min_frames=12)
                if turn_g == 'male':
                    male_turns.append(t)
                elif turn_g == 'female':
                    female_turns.append(t)
            if male_turns and female_turns:
                minority = female_turns if len(male_turns) >= len(female_turns) else male_turns
                if _same_voice_across_pitch_change(files, sid_turns, sid, minority):
                    continue
                min_gender = 'female' if minority is female_turns else 'male'
                maj_gender = 'male' if min_gender == 'female' else 'female'
                registry[sid]['gender'] = maj_gender
                new_id = f'SPEAKER_{len(registry) + 1:02d}'
                longest = max(minority, key=lambda x: float(x['end']) - float(x['start']))
                registry[new_id] = dict(
                    id=new_id,
                    name=f'Personaj {len(registry) + 1}',
                    gender=min_gender,
                    ageGroup='young',
                    description=f'F0-separated {min_gender} voice',
                    reference=dict(start=float(longest['start']), end=min(float(longest['end']), float(longest['start']) + 3.5)),
                )
                for t in minority:
                    t['speakerId'] = new_id
        refine_speakers_acoustically(files, registry, turns, features=features)
    return py_res, features, round(perf_counter() - started, 3)


def start_speaker_analysis(context, files):
    """Keep headroom for Whisper. A small or busy GPU runs the stages in order."""
    if (not hasattr(context, 'resources') or hasattr(context, 'speaker_task')
            or settings.audio_device == 'cpu' or not files
            or not any(stage.name == 'detecting_speakers' for stage in getattr(context, 'stages', ()))):
        return
    import torch
    from concurrent.futures import ThreadPoolExecutor
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        return
    executor = context.resources.enter_context(ThreadPoolExecutor(max_workers=1))
    context.speaker_task = (tuple(files), executor.submit(_prepare_local, tuple(files)))


def detect(path,context):
    root=path.parent.parent
    target=root/'transcripts'
    if target.resolve()!=target or target.is_junction():
        raise ValueError('Invalid workspace')
    transcript=json.loads((target/'transcript.json').read_text(encoding='utf-8'))
    files=[]
    total=0.0
    for part in context.results['separating_dialogue']['output']['parts']:
        name=part['dialogue']
        if '/' in name or '\\' in name:
            raise ValueError('Invalid voice filename')
        file=root/'stems'/name
        info=sf.info(file)
        files.append((file,total,info.duration))
        total+=info.duration
    registry,turns={},[]
    method='gemini_reference_audio'
    task = getattr(context, 'speaker_task', None)
    if task is not None:
        del context.speaker_task
    prepared = None
    if task is not None and task[0] == tuple(files):
        try:
            prepared = task[1].result()
        except Exception:
            # Keep the normal synchronous path available on resource contention.
            pass
    prefetched = prepared is not None and prepared[0] is not None
    if not prefetched:
        context.check_stop()
        prepared = _prepare_local(files)
    py_res, features, local_seconds = prepared
    if py_res is not None:
        registry, turns = py_res
        method='pyannote_multimodal'
        context.report(70)
    else:
        for start in range(0,int(np.ceil(total)),60):
            context.check_stop()
            context.report(int(100*start/max(total,1)))
            end=min(total,start+60)
            if not any(s['start']<end and s['end']>start for s in transcript['segments']):
                continue
            if len(registry)>30:
                raise ValueError('More than 30 reference voices require manual grouping')
            parts=[{'text':'Audio diarization only. Identify anonymous voices, never real people. '
                'Use existing SPEAKER IDs by comparing the labelled reference clips. New distinct voices use NEW_1 etc. '
                'For each new voice, classify gender (female, male, unknown) and approximate ageGroup '
                '(child for under 10 years old, young for teen/young adult, adult for middle-aged, senior for elderly, unknown) '
                'Use voice timbre first. In crowded frames ignore silent listeners and allow offscreen voices. '
                'Never assign a voice based on who is visible alone. '
                'Voice descriptions must cover audible pitch, timbre, pace and accent only. Do not infer sensitive traits. '
                'UNKNOWN or uncertain=true if ambiguous. Return turns ONLY for the final MAIN clip. '
                'start/end are seconds relative to MAIN. Preserve overlapping turns for simultaneous speech. '
                'Do not force a match based on text, emotion or a character name. Return all new voice descriptions. '
                'Existing IDs (NEVER reuse an ID for a different gender or different voice; use NEW_1, NEW_2 instead): '
                +json.dumps({k: f"{v.get('gender','unknown')}, {v.get('ageGroup','unknown')}" for k, v in registry.items()})}]
            frames_manifest=root/'frames/manifest.json'
            if frames_manifest.is_file():
                frames_data=json.loads(frames_manifest.read_text(encoding='utf-8'))
                win_frames=[f for f in frames_data.get('frames',[]) if any(start<=r['time']<=end for r in f.get('references',[]))][:8]
                for frame in win_frames:
                    img=(root/frame['file']).resolve()
                    if img.is_file() and img.is_relative_to((root/'frames').resolve()) and img.stat().st_size<=settings.frame_max_bytes:
                        ref_times=[r['time'] for r in frame.get('references',[]) if start<=r['time']<=end]
                        if ref_times:
                            parts.append({'text':f'FRAME {ref_times[0]-start:.1f}s'})
                        parts.append({'inlineData':{'mimeType':'image/jpeg','data':base64.b64encode(img.read_bytes()).decode()}})
            seconds=end-start
            for identity,voice in registry.items():
                ref=voice['reference']
                clip=read_clip(files,ref['start'],ref['end'])
                parts.extend([{'text':'REFERENCE '+identity},audio_part(clip)])
                seconds+=len(clip)/16000
            parts.extend([{'text':'MAIN clip'},audio_part(read_clip(files,start,end))])
            payload={'contents':[{'role':'user','parts':parts}], 'generationConfig':{
                'temperature':0,'responseMimeType':'application/json','responseJsonSchema':response_schema(Diarization)}}
            response=context.generate(root,settings.gemini_analysis_model,payload,audio_seconds=seconds)
            candidate=response.get('candidates',[{}])[0]
            if candidate.get('finishReason')!='STOP':
                raise ValueError('Incomplete speaker response')
            text=''.join(p.get('text','') for p in candidate.get('content',{}).get('parts',[]) if not p.get('thought'))
            prev_ids=set(registry)
            prev_turn_count=len(turns)
            integrate(Diarization.model_validate_json(text),registry,turns,start,end-start)
            _split_mismatched_chunk_turns(files,registry,turns,prev_ids,prev_turn_count)
        refine_speakers_acoustically(files,registry,turns,features=features)
    verify_speakers_multimodal(path,root,files,registry,context,turns=turns,transcript_segments=transcript['segments'])
    refine_speakers_acoustically(files,registry,turns,features=features)
    turns.sort(key=lambda t:(t['start'],t['end']))
    overlaps=[]
    for i,turn in enumerate(turns):
        for other in turns[i+1:]:
            if other['start']>=turn['end']:
                break
            if turn['speakerId'] and other['speakerId'] and turn['speakerId']!=other['speakerId']:
                overlaps.append(dict(start=other['start'],end=min(turn['end'],other['end']),
                    speakerIds=[turn['speakerId'],other['speakerId']]))
    clean = _exclusive_turns(turns)
    for seg in transcript['segments']:
        _assign_segment(seg, turns, clean)
    _reassign_gender_mismatched_segments(files,registry,turns,transcript['segments'])
    transcript['segments']=_merge_breath_groups(transcript['segments'])
    output=dict(speakers=list(registry.values()),turns=turns,overlaps=overlaps,segments=transcript['segments'],
                manualReviewRequired=True,method=method)
    temp=target/'speakers.tmp'
    temp.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(target/'speakers.json')
    return dict(file='transcripts/speakers.json',speakerCount=len(registry),overlapCount=len(overlaps),
                analysisPrefetched=prefetched, localAnalysisSeconds=local_seconds,
                speakers=list(registry.values()),manualReviewRequired=True)
