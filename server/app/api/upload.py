import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import ClientDisconnect
from app.api.jobs import read
from app.core.config import settings
from app.core.database import collection
from app.schemas.job import Job
from app.services.cleanup_service import SCOPE
from app.services.ffmpeg_service import probe
from app.utils.file_utils import validate_video

router = APIRouter(prefix="/api/jobs")
OVERHEAD = 16384


class VideoPart:
    """Stream one multipart field to a server-selected file."""
    def __init__(self, stream, boundary, limit):
        self.stream = stream
        self.limit = limit
        self.size = 0
        self.name = None
        self.done = False
        self.headers = {}
        self.header_bytes = 0
        self.parser = MultipartParser(boundary, {
            "on_part_begin": self.begin, "on_header_field": self.field,
            "on_header_value": self.value, "on_header_end": self.header,
            "on_headers_finished": self.validate, "on_part_data": self.write,
            "on_end": self.end})

    def begin(self):
        if self.name is not None:
            raise ValueError()
        self.key = self.val = b""

    def append(self, data, start, end):
        self.header_bytes += end - start
        if self.header_bytes > OVERHEAD:
            raise ValueError()
        return data[start:end]

    def field(self, *args):
        self.key += self.append(*args)

    def value(self, *args):
        self.val += self.append(*args)

    def header(self):
        self.headers[self.key.lower()] = self.val
        self.key = self.val = b""

    def validate(self):
        _, opts = parse_options_header(self.headers.get(b"content-disposition", b""))
        if opts.get(b"name") != b"video":
            raise ValueError()
        self.name = opts.get(b"filename", b"").decode()
        validate_video(self.name, 1)

    def write(self, data, start, end):
        self.size += end - start
        if self.size > self.limit:
            raise HTTPException(413, "Video hajmi limitdan oshdi")
        self.stream.write(memoryview(data)[start:end])

    def end(self):
        self.done = True


@router.post("/{job_id}/upload", openapi_extra={"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["video"],
    "properties": {"video": {"type": "string", "format": "binary"}}}}}}})
async def upload(job_id: UUID, request: Request, jobs=Depends(collection)) -> Job:
    kind, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary", b"")
    if kind != b"multipart/form-data" or not 0 < len(boundary) <= 70:
        raise HTTPException(415, "Multipart video kerak")
    limit = settings.max_upload_size_mb * 1024**2
    length = request.headers.get("content-length", "0")
    if not length.isdigit() or int(length) > limit + OVERHEAD:
        raise HTTPException(413, "So‘rov hajmi limitdan oshdi")
    key = {**SCOPE, "jobId": str(job_id)}
    folder = request.app.state.store.path(str(job_id)) / "input"
    if folder.is_symlink() or folder.is_junction() or folder.resolve() != folder:
        raise HTTPException(400, "Papka yaroqsiz")
    now = datetime.now(UTC)
    doc = await asyncio.to_thread(jobs.find_one_and_update,
        {**key, "inputFileKey": None, "status": {"$in": ["created", "failed", "cancelled"]}, "expiresAt": {"$gt": now}},
        {"$set": {"status": "uploading", "currentStage": "uploading", "updatedAt": now, "error": None}})
    if doc is None:
        if not await asyncio.to_thread(jobs.find_one, key):
            raise HTTPException(404, "Vazifa topilmadi")
        raise HTTPException(409, "Vazifa yuklash uchun tayyor emas")

    partial = folder / "video.part"
    state = {**key, "status": "uploading"}
    finished = False
    status = "failed"
    message = "Video saqlanmadi"
    received = 0
    try:
        with partial.open("xb") as stream:
            part = VideoPart(stream, boundary, limit)
            async for chunk in request.stream():
                received += len(chunk)
                if received > limit + OVERHEAD:
                    raise HTTPException(413, "So‘rov hajmi limitdan oshdi")
                if chunk:
                    await asyncio.to_thread(part.parser.write, chunk)
            if not part.done or not part.name:
                raise ValueError()
            validate_video(part.name, part.size)
        suffix = Path(part.name).suffix.lower()
        duration, video = await asyncio.to_thread(probe, partial, suffix, part.size)
        if await request.is_disconnected():
            raise ClientDisconnect()
        target = folder / ("video" + suffix)
        partial.replace(target)
        store = request.app.state.store
        stamp = datetime.now(UTC)
        changes = dict(status="uploaded", currentStage="uploaded", video=video.model_dump(),
                       originalFileName=part.name, inputFileKey=f"input/{target.name}",
                       durationSeconds=duration, updatedAt=stamp, error=None,
                       expiresAt=stamp + timedelta(hours=settings.file_retention_hours))
        if hasattr(store, "upload_file"):
            from app.workers.r2_uploads import pending_upload
            changes["r2Input"] = pending_upload()
        result = await asyncio.to_thread(jobs.update_one, state, {"$set": changes})
        if not result.matched_count:
            target.unlink(missing_ok=True)
            raise HTTPException(409, "Vazifa holati o‘zgardi")
        finished = True
        if "r2Input" in changes and hasattr(request.app.state, "r2_wake"):
            request.app.state.r2_wake.set()
        return read({**doc, **changes})
    except (ClientDisconnect, asyncio.CancelledError) as exc:
        status, message = "cancelled", "Yuklash bekor qilindi"
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise HTTPException(499, message)
    except ValueError:
        message = "Bitta yaroqli video fayl yuboring"
        raise HTTPException(422, message)
    except HTTPException as exc:
        message = exc.detail
        raise
    finally:
        if not finished:
            try:
                partial.unlink(missing_ok=True)
            finally:
                await asyncio.to_thread(jobs.update_one, state, {"$set": {
                    "status": status, "currentStage": status, "error": message, "updatedAt": datetime.now(UTC)}})
