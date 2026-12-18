from fastapi import APIRouter, Request
from pymongo.errors import PyMongoError
from app.core.config import settings
from app.schemas.response import Health
from app.utils.device_utils import system_info

router = APIRouter(prefix="/api")


@router.get("/health")
def health(request: Request) -> Health:
    jobs = request.app.state.jobs
    state = "unavailable" if settings.mongodb_uri.get_secret_value() else "unconfigured"
    if jobs is not None:
        try:
            jobs.database.command("ping")
            state = "connected"
        except PyMongoError:
            state = "unavailable"
    return Health(mongodb=state, maxUploadSizeMB=settings.max_upload_size_mb)


if settings.app_env == "development":
    router.get("/system/info")(system_info)
