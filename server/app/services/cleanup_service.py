from datetime import UTC, datetime
from app.core.config import settings
from app.core.logging import log

SCOPE = {"ownerApp": "ai-dubbing-v1", "provider": settings.storage_provider}


def recover_uploads(jobs, store):
    """Only run before accepting traffic in the single-process server."""
    if settings.storage_provider != "local":
        return
    query = {**SCOPE, "status": "uploading"}
    for doc in jobs.find(query):
        try:
            folder = store.path(doc["jobId"]) / "input"
            if folder.resolve() != folder or folder.is_junction() or folder.is_symlink():
                continue
            for suffix in ("part", "mp4", "mkv", "mov", "webm"):
                (folder / ("video." + suffix)).unlink(missing_ok=True)
            jobs.update_one({**query, "_id": doc["_id"]}, {"$set": {
                "status": "failed", "currentStage": "failed", "updatedAt": datetime.now(UTC),
                "error": "Server qayta ishga tushdi. Videoni qayta yuklang."}})
        except (ValueError, OSError) as exc:
            log.warning("Upload cleanup %s", type(exc).__name__)


def sweep(jobs, store):
    now = datetime.now(UTC)
    query = {**SCOPE, "expiresAt": {"$lte": now}, "purgeAt": {"$exists": False},
             "status": {"$nin": ["processing", "uploading", "queued"]}}
    for doc in jobs.find(query):
        try:
            store.remove(doc["jobId"])
            jobs.update_one({"_id": doc["_id"]}, {"$set": {
                "status": "expired", "updatedAt": now, "purgeAt": now}})
        except Exception as exc:
            log.warning("Cleanup %s", type(exc).__name__)
