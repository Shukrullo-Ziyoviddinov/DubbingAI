import threading
import time

from fastapi import HTTPException, Request
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from .config import settings
from .logging import log

_connect_lock = threading.Lock()


def connect(app, retries: int = 2) -> bool:
    uri = settings.mongodb_uri.get_secret_value()
    if not uri:
        return False
    if getattr(app.state, "jobs", None) is not None:
        return True
    with _connect_lock:
        if getattr(app.state, "jobs", None) is not None:
            return True
        for attempt in range(max(1, retries)):
            client = None
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=15000, timeoutMS=20000, tz_aware=True)
                jobs = client[settings.mongodb_database][settings.mongodb_jobs_collection]
                jobs.database.command("ping")
                jobs.create_index("jobId", unique=True, sparse=True)
                jobs.create_index([("ownerApp", 1), ("provider", 1), ("status", 1), ("queuedAt", 1)])
                jobs.create_index("purgeAt", expireAfterSeconds=0)
                app.state.jobs = jobs
                app.state.client = client
                return True
            except (PyMongoError, ValueError) as exc:
                if client is not None:
                    client.close()
                log.warning("Atlas ulanishi yoki indeks xatosi (%d/%d): %s", attempt + 1, max(1, retries), type(exc).__name__)
                if attempt + 1 < retries:
                    time.sleep(1.0)
        return False


def collection(request: Request):
    jobs = request.app.state.jobs
    if jobs is None:
        connect(request.app, retries=1)
        jobs = request.app.state.jobs
    if jobs is None:
        raise HTTPException(503, "MongoDB ulanmagan. Server sozlamalarini tekshiring.")
    return jobs
