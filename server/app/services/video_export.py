"""Video and audio export: stream-copy video muxing (MP4/MKV) + WAV/MP3 + FFprobe verification."""
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from app.core.config import settings


class VideoExport(Protocol):
    def export_video(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...


def _ffprobe_verify(file_path: Path, expect_video: bool, min_audio_streams: int) -> dict:
    cmd = [
        settings.ffprobe_path,
        '-v',
        'error',
        '-show_entries',
        'format=duration,size,format_name:stream=index,codec_type,codec_name,width,height,channels,sample_rate',
        '-of',
        'json',
        str(file_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    info = json.loads(result.stdout)
    fmt = info.get('format') or {}
    duration = float(fmt.get('duration') or 0)
    size = file_path.stat().st_size
    if not math.isfinite(duration) or duration <= 0 or size <= 0:
        raise ValueError(f'Invalid exported duration or size for {file_path.name}')
    streams = info.get('streams') or []
    videos = [s for s in streams if s.get('codec_type') == 'video']
    audios = [s for s in streams if s.get('codec_type') == 'audio']
    if expect_video and not videos:
        raise ValueError(f'Missing video stream in {file_path.name}')
    if len(audios) < min_audio_streams:
        raise ValueError(f'Expected at least {min_audio_streams} audio stream(s) in {file_path.name}')
    return dict(
        durationSeconds=round(duration, 3),
        sizeBytes=size,
        videoCodec=videos[0].get('codec_name') if videos else None,
        audioCodecs=[a.get('codec_name') for a in audios],
        audioStreams=len(audios),
    )


def _mux_container(
    source_video: Path,
    dubbed_wav: Path,
    destination: Path,
    container: str,
    keep_original_audio: bool,
    selected_track: int | None,
    orig_lang: str,
) -> bool:
    """Mux original video (stream copy) with Uzbek dubbed audio and optional original audio track."""
    tmp = destination.with_suffix(f'.tmp.{container}')
    has_orig_audio = keep_original_audio and selected_track is not None

    def build_cmd(orig_audio_codec: str) -> list[str]:
        cmd = [
            settings.ffmpeg_path,
            '-y',
            '-v',
            'error',
            '-i',
            str(source_video),
            '-i',
            str(dubbed_wav),
            '-map',
            '0:v:0',
            '-map',
            '1:a:0',
        ]
        if has_orig_audio:
            cmd.extend(['-map', f'0:{selected_track}'])
        cmd.extend(
            [
                '-c:v',
                'copy',
                '-c:a:0',
                'aac',
                '-b:a:0',
                '192k',
                '-metadata:s:a:0',
                'language=uzb',
                '-metadata:s:a:0',
                'title=Uzbek (Dubbed)',
                '-disposition:a:0',
                'default',
            ]
        )
        if has_orig_audio:
            cmd.extend(['-c:a:1', orig_audio_codec])
            if orig_audio_codec == 'aac':
                cmd.extend(['-b:a:1', '192k'])
            cmd.extend(
                [
                    '-metadata:s:a:1',
                    f'language={orig_lang or "und"}',
                    '-metadata:s:a:1',
                    'title=Original',
                    '-disposition:a:1',
                    '0',
                ]
            )
        if container == 'mp4':
            cmd.extend(['-movflags', '+faststart'])
        cmd.extend(['-shortest', str(tmp)])
        return cmd

    try:
        subprocess.run(build_cmd('copy'), check=True, capture_output=True, timeout=180)
        tmp.replace(destination)
        return True
    except subprocess.SubprocessError:
        tmp.unlink(missing_ok=True)
        if has_orig_audio:
            # Fallback: re-encode only the secondary original audio stream if container rejects stream copy.
            subprocess.run(build_cmd('aac'), check=True, capture_output=True, timeout=180)
            tmp.replace(destination)
            return True
        raise


def export_video(path: Path, context) -> dict:
    """Export dubbed MP4, MKV (stream-copied video), WAV, and MP3 with FFprobe verification."""
    root = path.parent.parent
    dubbed_wav = root / 'mix/dubbed_audio.wav'
    if not dubbed_wav.is_file():
        raise ValueError('Mixed dubbed audio is required before export')

    output_dir = root / 'output'
    output_dir.mkdir(exist_ok=True)
    if output_dir.resolve() != output_dir or output_dir.is_junction():
        raise ValueError('Invalid output directory')

    video_info = context.doc.get('video') or {}
    tracks = video_info.get('tracks') or []
    selected_track = context.doc.get('selectedTrack')
    if selected_track is None and tracks:
        selected_track = next((t['index'] for t in tracks if t.get('default')), tracks[0]['index'])
    orig_lang = 'und'
    if selected_track is not None:
        orig_lang = next((t.get('language', 'und') for t in tracks if t.get('index') == selected_track), 'und')

    keep_original = bool(context.doc.get('keepOriginalAudio', False)) and bool(tracks)
    min_streams = 2 if keep_original else 1

    context.check_stop()
    context.report(15)

    mp4_path = output_dir / 'dubbed.mp4'
    _mux_container(path, dubbed_wav, mp4_path, 'mp4', keep_original, selected_track, orig_lang)

    context.check_stop()
    context.report(45)

    mkv_path = output_dir / 'dubbed.mkv'
    _mux_container(path, dubbed_wav, mkv_path, 'mkv', keep_original, selected_track, orig_lang)

    context.check_stop()
    context.report(70)

    wav_out = output_dir / 'dubbed.wav'
    tmp_wav = output_dir / 'dubbed.tmp.wav'
    shutil.copyfile(dubbed_wav, tmp_wav)
    tmp_wav.replace(wav_out)

    mp3_out = output_dir / 'dubbed.mp3'
    tmp_mp3 = output_dir / 'dubbed.tmp.mp3'
    subprocess.run(
        [
            settings.ffmpeg_path,
            '-y',
            '-v',
            'error',
            '-i',
            str(dubbed_wav),
            '-codec:a',
            'libmp3lame',
            '-b:a',
            '192k',
            str(tmp_mp3),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    tmp_mp3.replace(mp3_out)

    context.check_stop()
    context.report(90)

    files = {
        'mp4': {'file': 'output/dubbed.mp4', **_ffprobe_verify(mp4_path, expect_video=True, min_audio_streams=min_streams)},
        'mkv': {'file': 'output/dubbed.mkv', **_ffprobe_verify(mkv_path, expect_video=True, min_audio_streams=min_streams)},
        'wav': {'file': 'output/dubbed.wav', **_ffprobe_verify(wav_out, expect_video=False, min_audio_streams=1)},
        'mp3': {'file': 'output/dubbed.mp3', **_ffprobe_verify(mp3_out, expect_video=False, min_audio_streams=1)},
    }

    manifest_payload = dict(
        primaryFile='output/dubbed.mp4',
        videoReencoded=False,
        originalAudioPreserved=keep_original,
        verified=True,
        formats=files,
    )
    tmp_manifest = output_dir / 'manifest.tmp'
    tmp_manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp_manifest.replace(output_dir / 'manifest.json')

    if settings.storage_provider == 'r2':
        from app.services.storage_service import storage

        r2 = storage()
        job_id = context.doc.get('jobId') or root.name
        r2_types = {
            'dubbed.mp4': 'video/mp4',
            'dubbed.mkv': 'video/x-matroska',
            'dubbed.wav': 'audio/wav',
            'dubbed.mp3': 'audio/mpeg',
            'manifest.json': 'application/json',
        }
        for name, ctype in r2_types.items():
            r2.upload_file(job_id, output_dir / name, f'output/{name}', content_type=ctype)

    context.report(100)

    return dict(
        file='output/manifest.json',
        primaryFile='output/dubbed.mp4',
        videoReencoded=False,
        originalAudioPreserved=keep_original,
        verified=True,
        formats={k: v['file'] for k, v in files.items()},
        mp4SizeBytes=files['mp4']['sizeBytes'],
        mkvSizeBytes=files['mkv']['sizeBytes'],
        wavSizeBytes=files['wav']['sizeBytes'],
        mp3SizeBytes=files['mp3']['sizeBytes'],
    )
