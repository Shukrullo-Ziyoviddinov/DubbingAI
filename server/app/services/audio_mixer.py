"""Professional audio mixing: dialogue EQ/compression/reverb, sidechain ducking, loudness & anti-clipping."""
import json
import math
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from app.core.config import settings


class AudioMixer(Protocol):
    def mix_background(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...


def _rms_db(samples: np.ndarray) -> float:
    if not len(samples):
        return -90.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-9:
        return -90.0
    return round(20.0 * math.log10(rms), 2)


def _suppress_dialogue_leakage(bg_path: Path, sr: int, intervals: list[tuple[float, float]]) -> int:
    """Attenuate 250-3600 Hz speech-band leakage in background.wav during original dialogue intervals."""
    if not intervals:
        return 0
    data, file_sr = sf.read(bg_path, dtype='float32', always_2d=True)
    n = len(data)
    if n < 32 or file_sr <= 8000:
        return 0

    mask = np.zeros(n, dtype=np.float32)
    ramp = max(1, int(round(0.04 * file_sr)))
    applied = 0
    for start, end in intervals:
        s = max(0, int(round(start * file_sr)))
        e = min(n, int(round(end * file_sr)))
        if e <= s:
            continue
        applied += 1
        mask[s:e] = 1.0
        r_in = min(ramp, s)
        if r_in > 0:
            mask[s - r_in:s] = np.maximum(mask[s - r_in:s], np.linspace(0.0, 1.0, r_in, dtype=np.float32))
        r_out = min(ramp, n - e)
        if r_out > 0:
            mask[e:e + r_out] = np.maximum(mask[e:e + r_out], np.linspace(1.0, 0.0, r_out, dtype=np.float32))

    if not applied:
        return 0

    sos = butter(4, [250.0, min(3600.0, file_sr * 0.45)], btype='bandpass', fs=file_sr, output='sos')
    speech_band = sosfiltfilt(sos, data, axis=0).astype(np.float32)
    non_speech = data - speech_band
    # Suppress speech band by ~12 dB (0.25x) and gently duck overall bed by ~3 dB (0.70x) during dialogue.
    m = mask[:, None]
    suppressed = non_speech * (1.0 - 0.30 * m) + speech_band * (1.0 - 0.75 * m)
    tmp = bg_path.with_suffix('.sup.wav')
    sf.write(tmp, suppressed, file_sr, subtype='FLOAT')
    tmp.replace(bg_path)
    return applied


def _concat_background(root: Path, stems_output: dict, dest: Path) -> tuple[int, float]:
    parts = stems_output.get('parts') or []
    if not parts:
        raise ValueError('No background stem parts found')
    first_info = sf.info(root / 'stems' / parts[0]['background'])
    sr = first_info.samplerate
    channels = first_info.channels
    tmp = dest.with_suffix('.tmp.wav')
    total_frames = 0
    with sf.SoundFile(tmp, 'w', samplerate=sr, channels=channels, subtype='FLOAT') as writer:
        for part in parts:
            src = (root / 'stems' / part['background']).resolve()
            if not src.is_relative_to((root / 'stems').resolve()) or not src.is_file():
                raise ValueError('Invalid background stem path')
            with sf.SoundFile(src) as reader:
                while True:
                    block = reader.read(sr * 10, dtype='float32', always_2d=True)
                    if not len(block):
                        break
                    if block.shape[1] == 1 and channels == 2:
                        block = np.repeat(block, 2, axis=1)
                    writer.write(block)
                    total_frames += len(block)
    tmp.replace(dest)
    return sr, total_frames / sr


def mix_audio(path: Path, context) -> dict:
    """Mix synchronized Uzbek dialogue with original background music and SFX."""
    root = path.parent.parent
    speech_path = root / 'sync/dubbed_speech.wav'
    sync_manifest_path = root / 'sync/manifest.json'
    if not speech_path.is_file() or not sync_manifest_path.is_file():
        raise ValueError('Synchronized speech is required before mixing')

    stems_output = (context.results.get('separating_dialogue') or {}).get('output')
    if not stems_output:
        raise ValueError('Background stems are required before mixing')

    mix_dir = root / 'mix'
    mix_dir.mkdir(exist_ok=True)
    if mix_dir.resolve() != mix_dir or mix_dir.is_junction():
        raise ValueError('Invalid mix directory')

    context.check_stop()
    context.report(15)

    bg_full = mix_dir / 'background_full.wav'
    bg_sr, bg_duration = _concat_background(root, stems_output, bg_full)

    # Suppress leaked original actor voice in background.wav during original dialogue intervals.
    intervals = []
    transcript_path = root / 'transcripts/transcript.json'
    if transcript_path.is_file():
        tr = json.loads(transcript_path.read_text(encoding='utf-8'))
        intervals = [(float(s['start']), float(s['end'])) for s in tr.get('segments', []) if float(s['end']) > float(s['start'])]
    if not intervals:
        sm = json.loads(sync_manifest_path.read_text(encoding='utf-8'))
        intervals = [(float(s['originalStart']), float(s['originalEnd'])) for s in sm.get('segments', [])]
    suppressed_count = _suppress_dialogue_leakage(bg_full, bg_sr, intervals)

    # Measure raw dialogue vs background balance on active speech intervals.
    speech_raw, speech_sr = sf.read(speech_path, dtype='float32')
    if speech_raw.ndim > 1:
        speech_raw = speech_raw.mean(axis=1)
    active_mask = np.abs(speech_raw) > 0.005
    dialogue_rms_db = _rms_db(speech_raw[active_mask]) if np.any(active_mask) else -90.0

    bg_data, _ = sf.read(bg_full, dtype='float32', always_2d=True)
    bg_mono = bg_data.mean(axis=1)
    bg_rms_db = _rms_db(bg_mono)

    # Apply subtle room reverb only for shouting; keep normal dialogue studio-clean.
    emotions_path = root / 'transcripts/emotions.json'
    has_shouting = False
    if emotions_path.is_file():
        emotions = json.loads(emotions_path.read_text(encoding='utf-8'))
        has_shouting = any(
            'shouting' in (p.get('delivery') or [])
            for p in emotions.get('performances', [])
        )
    reverb_filter = ',aecho=0.8:0.85:18:0.06' if has_shouting else ''

    context.check_stop()
    context.report(40)

    # Pre-gain background down slightly if it's louder than dialogue, then sidechain duck during speech.
    bg_trim_db = -3.0 if bg_rms_db > dialogue_rms_db - 6.0 and dialogue_rms_db > -60.0 else 0.0
    out_wav = mix_dir / 'dubbed_audio.wav'
    tmp_out = mix_dir / 'dubbed_audio.tmp.wav'

    filter_complex = (
        f'[0:a]aresample={bg_sr},aformat=channel_layouts=stereo,'
        f'highpass=f=100,agate=threshold=0.008:ratio=3:attack=5:release=120,'
        f'equalizer=f=3000:t=q:w=1.2:g=1.5,'
        f'acompressor=threshold=-18dB:ratio=3:attack=15:release=180:makeup=1.5dB'
        f'{reverb_filter},asplit=2[dlg_mix][dlg_sc];'
        f'[1:a]aresample={bg_sr},aformat=channel_layouts=stereo,volume={bg_trim_db}dB[bg_pre];'
        f'[bg_pre][dlg_sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=40:release=350:level_sc=1[bg_ducked];'
        f'[dlg_mix][bg_ducked]amix=inputs=2:duration=longest:normalize=0,'
        f'loudnorm=I=-16:TP=-1.5:LRA=11,'
        f'alimiter=limit=0.95:attack=5:release=50[out]'
    )

    cmd = [
        settings.ffmpeg_path,
        '-y',
        '-v',
        'error',
        '-i',
        str(speech_path),
        '-i',
        str(bg_full),
        '-filter_complex',
        filter_complex,
        '-map',
        '[out]',
        '-ar',
        str(bg_sr),
        '-ac',
        '2',
        '-c:a',
        'pcm_s16le',
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    tmp_out.replace(out_wav)

    context.check_stop()
    context.report(85)

    # Verify final output peak & balance.
    final_audio, final_sr = sf.read(out_wav, dtype='float32', always_2d=True)
    peak = float(np.max(np.abs(final_audio))) if len(final_audio) else 0.0
    if not np.isfinite(peak):
        raise ValueError('Non-finite audio samples in mixed output')
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-9)), 2)
    final_rms_db = _rms_db(final_audio.mean(axis=1))
    dialogue_to_bg_db = round(dialogue_rms_db - (bg_rms_db + bg_trim_db), 2)
    balance_ok = dialogue_to_bg_db >= 4.0 or dialogue_rms_db <= -60.0

    # Clean up intermediate concatenated background WAV to save disk space.
    bg_full.unlink(missing_ok=True)

    manifest_payload = dict(
        file='mix/dubbed_audio.wav',
        sampleRate=final_sr,
        channels=final_audio.shape[1],
        durationSeconds=round(len(final_audio) / final_sr, 3),
        peak=round(peak, 4),
        peakDbfs=peak_dbfs,
        clippingDetected=peak > 1.0,
        finalRmsDb=final_rms_db,
        dialogueRmsDb=dialogue_rms_db,
        backgroundRmsDb=bg_rms_db,
        backgroundTrimDb=bg_trim_db,
        dialogueToBackgroundDb=dialogue_to_bg_db,
        balanceStatus='ok' if balance_ok else 'review_recommended',
        reverbFilter=reverb_filter,
        loudnessTargetLufs=-16.0,
        leakageSuppressionApplied=suppressed_count > 0,
        suppressedIntervals=suppressed_count,
        backgroundDurationSeconds=round(bg_duration, 3),
    )
    tmp_manifest = mix_dir / 'manifest.tmp'
    tmp_manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp_manifest.replace(mix_dir / 'manifest.json')
    context.report(100)

    return dict(
        file='mix/manifest.json',
        audioFile='mix/dubbed_audio.wav',
        sampleRate=final_sr,
        channels=final_audio.shape[1],
        durationSeconds=manifest_payload['durationSeconds'],
        peakDbfs=peak_dbfs,
        clippingDetected=manifest_payload['clippingDetected'],
        balanceStatus=manifest_payload['balanceStatus'],
    )
