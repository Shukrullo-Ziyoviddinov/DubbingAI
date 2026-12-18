from datetime import UTC, datetime
from app.core.config import settings
from app.core.logging import log

SCOPE = {"ownerApp": "ai-dubbing-v1", "provider": settings.storage_provider}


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
