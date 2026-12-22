"""Professional audio mixing: dialogue EQ/compression/reverb, sidechain ducking, loudness & anti-clipping."""
import json
import math
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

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

    # Measure raw dialogue vs background balance on active speech intervals.
    speech_raw, speech_sr = sf.read(speech_path, dtype='float32')
    if speech_raw.ndim > 1:
        speech_raw = speech_raw.mean(axis=1)
    active_mask = np.abs(speech_raw) > 0.005
    dialogue_rms_db = _rms_db(speech_raw[active_mask]) if np.any(active_mask) else -90.0

    bg_data, _ = sf.read(bg_full, dtype='float32', always_2d=True)
    bg_mono = bg_data.mean(axis=1)
    bg_rms_db = _rms_db(bg_mono)

    # Determine subtle reverb based on emotion intensity/shouting cues if available.
    emotions_path = root / 'transcripts/emotions.json'
    has_intense = False
    if emotions_path.is_file():
        emotions = json.loads(emotions_path.read_text(encoding='utf-8'))
        has_intense = any(
            p.get('intensity') == 'high' or 'shouting' in (p.get('delivery') or [])
            for p in emotions.get('performances', [])
        )
    reverb_filter = 'aecho=0.8:0.88:24:0.12' if has_intense else 'aecho=0.8:0.85:18:0.07'

    context.check_stop()
    context.report(40)

    # Pre-gain background down slightly if it's louder than dialogue, then sidechain duck during speech.
    bg_trim_db = -3.0 if bg_rms_db > dialogue_rms_db - 6.0 and dialogue_rms_db > -60.0 else 0.0
    out_wav = mix_dir / 'dubbed_audio.wav'
    tmp_out = mix_dir / 'dubbed_audio.tmp.wav'

    filter_complex = (
        f'[0:a]aresample={bg_sr},aformat=channel_layouts=stereo,'
        f'highpass=f=85,equalizer=f=3000:t=q:w=1.2:g=2.0,'
        f'acompressor=threshold=-18dB:ratio=3:attack=15:release=180:makeup=2dB,'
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
