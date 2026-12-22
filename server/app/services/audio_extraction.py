"""Decode a single audio stream once, splitting only between PCM packets."""
import math
import shutil
import subprocess
from uuid import uuid4
import time

import numpy as np
import soundfile as sf

from app.core.config import settings

SEGMENT_SECONDS = 600


def decode(path, folder, track, context):
    rate, channels = track["sampleRate"], track["channels"]
    if not (1 <= channels <= 32 and 1 <= rate <= 768000):
        raise ValueError("Invalid audio format")
    # Keep each standard WAV comfortably under the RIFF size limit.
    seconds = min(SEGMENT_SECONDS, 3_000_000_000 // (4 * rate * channels))
    duration = context.doc["durationSeconds"]
    cmd = [settings.ffmpeg_path, "-nostdin", "-v", "error", "-xerror",
           "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska",
           "-i", str(path), "-map", f"0:{track['index']}", "-map_metadata", "-1",
           "-af", "asetpts=N/SR/TB", "-c:a", "pcm_f32le", "-f", "segment",
           "-segment_time", str(seconds), "-segment_format", "wav",
           "-reset_timestamps", "1", str(folder / "part_%06d.wav")]
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        try:
            started = time.monotonic()
            while proc.poll() is None:
                context.check_stop()
                if time.monotonic() - started > max(120, duration * 2):
                    raise TimeoutError()
                written = sum(f.stat().st_size for f in folder.glob("*.wav"))
                context.report(min(79, int(80 * written / max(1, duration * rate * channels * 4))))
                try:
                    proc.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                raise ValueError("FFmpeg failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def inspect_parts(folder, track, context):
    files = sorted(folder.glob("part_*.wav"))
    frames = 0
    peak = energy = 0.0
    parts = []
    last = time.monotonic()
    for i, file in enumerate(files):
        context.report(80 + 19 * i // len(files))
        with sf.SoundFile(file) as audio:
            if (audio.samplerate != track["sampleRate"] or audio.channels != track["channels"]
                    or audio.subtype != "FLOAT" or not audio.frames):
                raise ValueError("Unexpected WAV format")
            start = frames
            for samples in audio.blocks(blocksize=65536, dtype="float32"):
                context.check_stop()
                if time.monotonic() - last >= 1:
                    context.report(80 + 19 * i // len(files))
                    last = time.monotonic()
                if not np.isfinite(samples).all():
                    raise ValueError("Invalid audio samples")
                peak = max(peak, float(np.abs(samples).max()))
                energy += float(np.square(samples, dtype=np.float64).sum())
                frames += len(samples)
            if frames - start != audio.frames:
                raise ValueError("Incomplete audio")
            parts.append(dict(file=file.name, startFrame=start, frames=audio.frames))
    if not frames:
        raise ValueError("Empty audio")
    return dict(track=track, format="pcm_f32le", frames=frames, parts=parts,
                durationSeconds=frames / track["sampleRate"], peak=peak,
                rms=math.sqrt(energy / (frames * track["channels"])))


def extract(path, context):
    doc = context.doc
    tracks = doc["video"].get("tracks")
    if not tracks:
        from .ffmpeg_service import probe
        _, video = probe(path, path.suffix, path.stat().st_size)
        tracks = [t.model_dump() for t in video.tracks]
        context.save(video=video.model_dump())
    selected = doc.get("selectedTrack")
    if selected is None:
        selected = next((t["index"] for t in tracks if t["default"]), tracks[0]["index"])
        context.save(selectedTrack=selected)
    track = next(t for t in tracks if t["index"] == selected)
    root = path.parent.parent / "audio"
    if root.resolve() != root or root.is_junction() or root.is_symlink():
        raise ValueError("Invalid workspace")
    target = root / "original"
    folder = root / f"decode-{uuid4()}"
    folder.mkdir()
    try:
        decode(path, folder, track, context)
        result = inspect_parts(folder, track, context)
        context.check_stop()
        context.report(99)
        if target.exists():
            if target.resolve() != target or target.is_junction():
                raise ValueError("Invalid output directory")
            shutil.rmtree(target)
        folder.rename(target)
    finally:
        if folder.exists():
            shutil.rmtree(folder)
    return result
