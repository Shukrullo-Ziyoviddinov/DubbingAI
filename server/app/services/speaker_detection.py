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
    if len(samples) < int(0.6 * sr):
        return None, None, 0
    try:
        import librosa

        frame_length = 2048
        hop_length = 256
        rms = librosa.feature.rms(y=samples, frame_length=frame_length, hop_length=hop_length)[0]
        if len(rms) == 0:
            return None, None, 0
        thresh = max(0.010, float(np.percentile(rms, 90)) * 0.25)
        f0, voiced_flag, voiced_probs = librosa.pyin(
            samples, fmin=75.0, fmax=320.0, sr=sr, frame_length=frame_length, hop_length=hop_length
        )
        n = min(len(rms), len(f0))
        mask = (
            (rms[:n] > thresh)
            & voiced_flag[:n]
            & (voiced_probs[:n] >= 0.50)
            & np.isfinite(f0[:n])
        )
        voiced = f0[:n][mask]
        if len(voiced) < 15:
            return None, None, int(len(voiced))
        return float(np.median(voiced)), float(np.percentile(voiced, 25)), int(len(voiced))
    except Exception:
        return None, None, 0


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


def refine_speakers_acoustically(files, registry: dict[str, dict], turns: list[dict]) -> None:
    """Verify speaker genders via vocal F0 and merge duplicate cross-chunk speakers via CAMPPlus embeddings."""
    if not registry or not files:
        return
    audios: dict[str, np.ndarray] = {}
    for sid, info in list(registry.items()):
        audio = _collect_speaker_audio(files, turns, sid)
        audios[sid] = audio
        med_f0, p25_f0, voiced_cnt = _estimate_f0_stats(audio)
        if med_f0 is not None and voiced_cnt >= 15 and info.get('ageGroup') != 'child':
            if med_f0 < 152.0:
                info['gender'] = 'male'
            elif med_f0 > 195.0 and (p25_f0 or 0.0) > 170.0:
                info['gender'] = 'female'

    embeddings: dict[str, np.ndarray] = {}
    for sid, audio in audios.items():
        emb = _extract_speaker_embedding(audio)
        if emb is not None:
            embeddings[sid] = emb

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
        if best_target and best_sim >= 0.72:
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


def verify_speakers_multimodal(video_path, root, files, registry: dict[str, dict], context) -> None:
    """Confirm each speaker's gender and ageGroup using BOTH their exact speaking frame and 3s audio clip."""
    if not registry or not files or not getattr(context, 'generate', None):
        return
    parts: list[dict] = [{
        'text': (
            'Verify the gender (female, male, unknown) and approximate ageGroup '
            '(child, young, adult, senior, unknown) of each speaker below by checking BOTH '
            'their video frame (person speaking at that timestamp) AND their voice audio clip. '
            'Pay close attention: never label an adult male as female or a female as male.'
        )
    }]
    audio_seconds = 0.0
    for sid, info in registry.items():
        ref = info.get('reference') or {}
        start = float(ref.get('start', 0.0))
        end = float(ref.get('end', start + 2.5))
        mid = (start + end) / 2.0
        parts.append({'text': f'{sid} (draft gender={info.get("gender")}, age={info.get("ageGroup")})'})
        frame_bytes = _extract_frame_jpeg(video_path, mid)
        if frame_bytes:
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(frame_bytes).decode()}})
        try:
            clip = read_clip(files, start, min(end, start + 3.5))
            if len(clip) > 0:
                parts.append(audio_part(clip))
                audio_seconds += len(clip) / 16000.0
        except Exception:
            pass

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
            if item.speakerId in registry:
                if item.gender in ('male', 'female'):
                    registry[item.speakerId]['gender'] = item.gender
                if item.ageGroup != 'unknown':
                    registry[item.speakerId]['ageGroup'] = item.ageGroup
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
        audio = _collect_speaker_audio(files, sid_turns, sid, max_seconds=6.0)
        med_f0, p25_f0, voiced_cnt = _estimate_f0_stats(audio)
        if med_f0 is None or voiced_cnt < 15:
            continue
        actual_gender = None
        if med_f0 < 152.0:
            actual_gender = 'male'
        elif med_f0 > 195.0 and (p25_f0 or 0.0) > 170.0:
            actual_gender = 'female'
        if actual_gender and actual_gender != expected_gender:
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


def _merge_breath_groups(segments: list[dict], max_gap: float = 0.55, max_duration: float = 10.0) -> list[dict]:
    """Merge consecutive short same-speaker cues into natural breath groups for smooth TTS prosody."""
    if len(segments) <= 1:
        return segments
    merged: list[dict] = [dict(segments[0])]
    for cur in segments[1:]:
        prev = merged[-1]
        prev_sids = prev.get('speakerIds') or []
        cur_sids = cur.get('speakerIds') or []
        gap = float(cur['start']) - float(prev['end'])
        prev_dur = float(prev['end']) - float(prev['start'])
        cur_dur = float(cur['end']) - float(cur['start'])
        combined_dur = float(cur['end']) - float(prev['start'])
        prev_text = str(prev.get('text') or '').strip()
        cur_text = str(cur.get('text') or '').strip()
        same_speaker = bool(prev_sids and cur_sids and prev_sids[0] == cur_sids[0])
        same_lang = prev.get('language') == cur.get('language')
        unfinished_clause = bool(prev_text and prev_text[-1] not in '.!?…')
        if (
            same_speaker
            and same_lang
            and 0.0 <= gap <= max_gap
            and combined_dur <= max_duration
            and len(prev_text) + len(cur_text) + 1 <= 220
            and (unfinished_clause or prev_dur <= 2.4 or cur_dur <= 2.4)
        ):
            prev['end'] = cur['end']
            prev['text'] = f'{prev_text} {cur_text}'.strip()
            prev['uncertain'] = bool(prev.get('uncertain') or cur.get('uncertain'))
            prev['speakerUncertain'] = bool(prev.get('speakerUncertain') or cur.get('speakerUncertain'))
        else:
            merged.append(dict(cur))
    return merged


@lru_cache(maxsize=1)
def _load_pyannote_pipeline():
    try:
        import torch
        from pyannote.audio import Pipeline

        token = settings.hf_token.get_secret_value() or None
        try:
            pipe = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', token=token)
        except Exception:
            pipe = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', local_files_only=True)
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
    py_res = _diarize_with_pyannote(files)
    if py_res is not None:
        registry,turns = py_res
        # Split any pyannote cluster that accidentally mixed clearly male (<142 Hz) and female (>195 Hz) turns.
        for sid in list(registry.keys()):
            sid_turns = [t for t in turns if t.get('speakerId') == sid and float(t['end']) - float(t['start']) >= 0.7]
            if len(sid_turns) < 2:
                continue
            male_turns, female_turns = [], []
            for t in sid_turns:
                clip = read_clip(files, float(t['start']), min(float(t['end']), float(t['start']) + 5.0))
                med_f0, p25_f0, vc = _estimate_f0_stats(clip)
                if med_f0 is None or vc < 12:
                    continue
                if med_f0 < 152.0:
                    male_turns.append(t)
                elif med_f0 > 195.0 and (p25_f0 or 0.0) > 170.0:
                    female_turns.append(t)
            if male_turns and female_turns:
                minority = female_turns if len(male_turns) >= len(female_turns) else male_turns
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
                'using audible vocal pitch/timbre and optional video frames. '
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
    refine_speakers_acoustically(files,registry,turns)
    verify_speakers_multimodal(path,root,files,registry,context)
    turns.sort(key=lambda t:(t['start'],t['end']))
    overlaps=[]
    for i,turn in enumerate(turns):
        for other in turns[i+1:]:
            if other['start']>=turn['end']:
                break
            if turn['speakerId'] and other['speakerId'] and turn['speakerId']!=other['speakerId']:
                overlaps.append(dict(start=other['start'],end=min(turn['end'],other['end']),
                    speakerIds=[turn['speakerId'],other['speakerId']]))
    for seg in transcript['segments']:
        matching=[t for t in turns if t['start']<seg['end'] and t['end']>seg['start']]
        overlap_by_sid={}
        for t in matching:
            sid=t.get('speakerId')
            if not sid:
                continue
            ov=max(0.0,min(t['end'],seg['end'])-max(t['start'],seg['start']))
            overlap_by_sid[sid]=overlap_by_sid.get(sid,0.0)+ov
        if not overlap_by_sid and turns:
            seg_mid=(seg['start']+seg['end'])/2.0
            nearest=min(
                (t for t in turns if t.get('speakerId')),
                key=lambda t: min(abs(t['start']-seg_mid), abs(t['end']-seg_mid)),
                default=None,
            )
            if nearest and min(abs(nearest['start']-seg_mid), abs(nearest['end']-seg_mid)) <= 1.2:
                overlap_by_sid[nearest['speakerId']]=0.05
        seg['speakerIds']=sorted(overlap_by_sid,key=lambda s:(-overlap_by_sid[s],s))
        seg['speakerUncertain']=not overlap_by_sid or any(t['uncertain'] or not t['speakerId'] for t in matching)
    transcript['segments']=_merge_breath_groups(transcript['segments'])
    output=dict(speakers=list(registry.values()),turns=turns,overlaps=overlaps,segments=transcript['segments'],
                manualReviewRequired=True,method=method)
    temp=target/'speakers.tmp'
    temp.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(target/'speakers.json')
    return dict(file='transcripts/speakers.json',speakerCount=len(registry),overlapCount=len(overlaps),
                speakers=list(registry.values()),manualReviewRequired=True)
