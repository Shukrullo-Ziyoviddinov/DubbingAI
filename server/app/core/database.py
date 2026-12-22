from fastapi import HTTPException, Request
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from .config import settings
from .logging import log


def connect(app):
    uri = settings.mongodb_uri.get_secret_value()
    if not uri:
        return
    client = None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=4000, timeoutMS=8000, tz_aware=True)
        jobs = client[settings.mongodb_database][settings.mongodb_jobs_collection]
        jobs.database.command("ping")
        jobs.create_index("jobId", unique=True, sparse=True)
        jobs.create_index([("ownerApp", 1), ("provider", 1), ("status", 1), ("queuedAt", 1)])
        jobs.create_index("purgeAt", expireAfterSeconds=0)
        app.state.jobs = jobs
        app.state.client = client
    except (PyMongoError, ValueError) as exc:
        if client is not None:
            client.close()
        log.warning("Atlas ulanishi yoki indeks xatosi %s", type(exc).__name__)


def collection(request: Request):
    jobs = request.app.state.jobs
    if jobs is None:
        raise HTTPException(503, "MongoDB ulanmagan. Server sozlamalarini tekshiring.")
    return jobs
