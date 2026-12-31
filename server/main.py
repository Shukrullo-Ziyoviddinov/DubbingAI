import asyncio
import hmac
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import uvicorn
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pymongo.errors import PyMongoError

from app.api import access, download, health, jobs, upload, voices
from app.core.config import ROOT, settings
from app.core.database import connect
from app.core.exceptions import invalid, unavailable
from app.core.logging import log
from app.services.cleanup_service import recover_uploads, sweep
from app.services.storage_service import R2Storage, storage
from app.workers.r2_uploads import consume_uploads
from app.workers.dubbing_worker import consume
from app.workers.edit_speech import EditSpeech

_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


async def cleanup(app, stop):
    while not stop.is_set():
        try:
            if app.state.jobs is not None:
                await asyncio.to_thread(sweep, app.state.jobs, app.state.store)
        except Exception as exc:
            log.warning("Tozalash xatosi %s", type(exc).__name__)
        try:
            await asyncio.wait_for(stop.wait(), 300)
        except TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app):
    app.state.jobs = app.state.client = None
    app.state.store = storage()
    for path in [settings.temp_dir, settings.model_dir]:
        (ROOT / path).mkdir(exist_ok=True, parents=True)
    await asyncio.to_thread(connect, app)
    if app.state.jobs is not None:
        await asyncio.to_thread(recover_uploads, app.state.jobs, app.state.store)
    stop = asyncio.Event()
    app.state.wake = asyncio.Event()
    app.state.edit_speech = EditSpeech(app.state.wake)
    app.state.r2_wake = asyncio.Event()
    tasks = [asyncio.create_task(cleanup(app, stop))]
    if app.state.jobs is not None:
        tasks.append(asyncio.create_task(consume(app.state.jobs, app.state.store, stop, app.state.wake,
                                                 app.state.r2_wake, app.state.edit_speech)))
        if isinstance(app.state.store, R2Storage):
            tasks.append(asyncio.create_task(consume_uploads(app.state.jobs, app.state.store, stop,
                                                             app.state.r2_wake)))
    try:
        yield
    finally:
        stop.set()
        app.state.wake.set()
        app.state.r2_wake.set()
        await asyncio.gather(*tasks)
        if app.state.client is not None:
            await asyncio.to_thread(app.state.client.close)


app = FastAPI(title=settings.app_name, lifespan=lifespan)
_origins = [settings.frontend_url.rstrip("/")]
if settings.app_env == "development" and "http://localhost:5173" not in _origins:
    _origins.append("http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Device-Id", "X-Admin-Password"],
)


@app.middleware("http")
async def security_guard(request: Request, call_next):
    path = request.url.path
    if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
        expected = settings.api_access_token.get_secret_value()
        if expected:
            auth = request.headers.get("authorization", "")
            bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            provided = request.headers.get("x-api-key", "").strip() or bearer
            if not provided or not hmac.compare_digest(provided, expected):
                return JSONResponse(status_code=401, content={"detail": "Ruxsat tokeni noto‘g‘ri yoki kiritilmagan"})

        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_per_minute:
            return JSONResponse(status_code=429, content={"detail": "So‘rovlar limiti oshdi. Biroz kuting."})
        bucket.append(now)
    return await call_next(request)


for error in (PyMongoError, OSError, BotoCoreError, ClientError):
    app.add_exception_handler(error, unavailable)
app.add_exception_handler(RequestValidationError, invalid)
app.include_router(health.router)
app.include_router(jobs.router)
app.include_router(upload.router)
app.include_router(voices.router)
app.include_router(download.router)
app.include_router(access.router)

CLIENT_DIST = ROOT.parent / "client/dist"
if (CLIENT_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=CLIENT_DIST / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def serve_index():
    index = CLIENT_DIST / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {"service": settings.app_name, "docs": "/docs"}


if __name__ == "__main__":
    uvicorn.run(app, host=settings.app_host, port=settings.app_port)
