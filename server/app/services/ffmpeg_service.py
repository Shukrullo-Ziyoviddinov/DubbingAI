import json
import math
import subprocess
from fastapi import HTTPException
from app.core.config import settings
from app.schemas.job import VideoInfo


def version(executable):
    try:
        result = subprocess.run([executable, "-version"], capture_output=True, timeout=4, check=True)
        return result.stdout.decode(errors="replace").splitlines()[0][:100]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def audio_track(stream):
    channels = int(stream.get("channels", 0))
    layout = stream.get("channel_layout") or {1: "mono", 2: "stereo"}.get(channels, f"{channels} ch")
    return dict(index=stream["index"], codec=stream.get("codec_name", "unknown"),
                language=stream.get("tags", {}).get("language", "und")[:20],
                channels=channels, layout=layout, sampleRate=int(stream.get("sample_rate", 0)),
                bitrate=int(stream.get("bit_rate", 0)) or None,
                default=bool(stream.get("disposition", {}).get("default")))


def probe(path, suffix, size):
    formats = "mov" if suffix in {".mp4", ".mov"} else "matroska"
    command = [settings.ffprobe_path, "-v", "error", "-protocol_whitelist", "file",
               "-format_whitelist", formats, "-show_entries",
               "format=duration,format_name:stream=index,codec_type,codec_name,width,height,channels,channel_layout,sample_rate,bit_rate:stream_tags=language:stream_disposition=attached_pic,default",
               "-of", "json", str(path)]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=45, check=True)
        info = json.loads(result.stdout)
        streams = info["streams"]
        video = next(s for s in streams if s["codec_type"] == "video"
                     and not s.get("disposition", {}).get("attached_pic"))
        duration = float(info["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0 or min(video["width"], video["height"]) <= 0:
            raise ValueError()
        return duration, VideoInfo(width=video["width"], height=video["height"],
            codec=video["codec_name"], audioTracks=sum(s["codec_type"] == "audio" for s in streams),
            tracks=[audio_track(s) for s in streams if s["codec_type"] == "audio"], sizeBytes=size)
    except FileNotFoundError:
        raise HTTPException(503, "FFprobe topilmadi")
    except (subprocess.SubprocessError, ValueError, StopIteration, KeyError, TypeError):
        raise HTTPException(422, "Video oqimi, formati yoki davomiyligi yaroqsiz")
