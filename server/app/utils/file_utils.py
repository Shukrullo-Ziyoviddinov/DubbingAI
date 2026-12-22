from pathlib import PureWindowsPath
from app.core.config import settings


def validate_video(name: str, size: int):
    path = PureWindowsPath(name)
    if (not name or len(name) > 255 or path.name != name or path.is_reserved() or
            any(c in name for c in '<>:"/\\|?*') or any(ord(c)<32 for c in name)
            or path.suffix.lower() not in {".mp4", ".mkv", ".mov", ".webm"}
            or not 0 < size <= settings.max_upload_size_mb * 1024**2):
        raise ValueError("Video nomi, formati yoki hajmi yaroqsiz")
