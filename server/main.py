import asyncio
from contextlib import asynccontextmanager
import uvicorn
from app.workers.dubbing_worker import consume
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pymongo.errors import PyMongoError
from botocore.exceptions import BotoCoreError, ClientError
from app.api import health, jobs, upload, voices, download
from app.core.config import settings, ROOT
from app.core.database import connect
from app.core.exceptions import invalid, unavailable
from app.core.logging import log
from app.services.storage_service import storage
from app.services.cleanup_service import sweep, recover_uploads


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
    tasks = [asyncio.create_task(cleanup(app, stop))]
    if app.state.jobs is not None:
        tasks.append(asyncio.create_task(consume(app.state.jobs, app.state.store, stop, app.state.wake)))
    try:
        yield
    finally:
        stop.set()
        app.state.wake.set()
        await asyncio.gather(*tasks)
        if app.state.client is not None:
            await asyncio.to_thread(app.state.client.close)


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_url],
                   allow_methods=["GET","POST","DELETE","PATCH"], allow_headers=["Content-Type"])
for error in (PyMongoError, OSError, BotoCoreError, ClientError):
    app.add_exception_handler(error, unavailable)
app.add_exception_handler(RequestValidationError, invalid)
app.include_router(health.router)
app.include_router(jobs.router)
app.include_router(upload.router)
app.include_router(voices.router)
app.include_router(download.router)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.app_host, port=settings.app_port)
