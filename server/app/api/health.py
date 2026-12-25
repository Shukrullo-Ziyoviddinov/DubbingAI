import os
import signal
import threading

from fastapi import APIRouter, HTTPException, Request
from pymongo.errors import PyMongoError
from app.core.config import settings
from app.core.database import connect
from app.schemas.response import Health
from app.utils.device_utils import system_info

router = APIRouter(prefix="/api")

_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@router.get("/health")
def health(request: Request) -> Health:
    jobs = request.app.state.jobs
    has_uri = bool(settings.mongodb_uri.get_secret_value())
    if jobs is None and has_uri:
        connect(request.app, retries=1)
        jobs = request.app.state.jobs
    state = "unavailable" if has_uri else "unconfigured"
    if jobs is not None:
        try:
            jobs.database.command("ping")
            state = "connected"
        except PyMongoError:
            state = "unavailable"
    return Health(mongodb=state, maxUploadSizeMB=settings.max_upload_size_mb)


@router.post("/system/shutdown")
def shutdown_server(request: Request):
    host = request.client.host if request.client else ""
    if host not in _LOCAL_HOSTS:
        raise HTTPException(403, "Faqat lokal qurilmadan to‘xtatish mumkin.")

    def _exit():
        client = getattr(request.app.state, "client", None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Timer(0.25, _exit).start()
    return {"status": "shutting_down"}


if settings.app_env == "development":
    router.get("/system/info")(system_info)

    @router.get('/ai/status')
    def ai_status():
        from app.services.gemini_client import prices
        return dict(provider='gemini', configured=bool(settings.gemini_api_key.get_secret_value()),
                    models=dict(transcription=settings.gemini_transcription_model,
                                analysis=settings.gemini_analysis_model, tts=settings.gemini_tts_model,
                                translation=settings.gemini_translation_model, qc=settings.gemini_qc_model),
                    pricing=prices())
