"""Ordered, restartable stages. Results must be small BSON-compatible documents."""
import time
from dataclasses import dataclass
from datetime import datetime, UTC, timedelta
from typing import Callable

from pymongo.errors import PyMongoError
from app.core.config import settings
from app.core.logging import log
from app.services.cleanup_service import SCOPE

MAX_ATTEMPTS = 3


class TemporaryFailure(Exception):
    """Adapters may raise this only for safely repeatable operations."""


class Paused(Exception):
    pass


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable
    version: int = 1
    weight: int = 1


def now():
    return datetime.now(UTC)


class Pipeline:
    def __init__(self, jobs, doc, stop, stages):
        self.jobs = jobs
        self.doc = doc
        self.stop = stop
        self.stages = stages
        self.active = {**SCOPE, "_id": doc["_id"], "status": "processing"}
        self.total = sum(stage.weight for stage in stages)
        self.results = {}
        self.completed = 0
        self.stage = stages[0]

    def save(self, **fields):
        updated = self.jobs.update_one({**self.active, "cancelRequested": False},
            {"$set": {**fields, "updatedAt": now()}})
        if not updated.matched_count:
            self.jobs.update_one({**self.active, "cancelRequested": True}, {"$set": {
                "status": "cancelled", "currentStage": "cancelled", "cancelRequested": False,
                "retryAt": None, "updatedAt": now()}})
            raise Paused()
        self.doc.update(fields)

    def check_stop(self):
        if self.stop.is_set():
            self.save(status="queued", currentStage="queued")
            raise Paused()

    def generate(self, workspace, model, payload, **usage):
        from app.services.gemini_client import GeminiClient
        client = GeminiClient(workspace)
        try:
            return client.generate(model, payload, check=self.check_stop, **usage)
        finally:
            try:
                client.sync_job(self.jobs, self.doc['jobId'])
            finally:
                client.close()

    def report(self, percent, **checkpoint):
        if not 0 <= percent <= 100:
            raise ValueError("Invalid progress")
        overall = (100 * self.completed + self.stage.weight * percent) // self.total
        self.save(stageProgress=percent, progress=min(99, overall), **checkpoint)

    def execute(self, path, revision):
        same = revision == self.doc.get("revision")
        previous = self.doc.get("stageResults", {}) if same else {}
        if not same:
            self.save(revision=revision, blockHashes=[], stageResults={}, attempt=0,
                      progress=0, stageProgress=0, retryAt=None)
        for stage in self.stages:
            self.stage = stage
            result = previous.get(stage.name)
            # Recreate file outputs after a crash or a new track selection.
            if stage.name == "extracting_audio":
                result = None
            if result and result["version"] == stage.version:
                self.results[stage.name] = result
                self.completed += stage.weight
                continue
            # A changed or unfinished stage invalidates all downstream results.
            previous = {}
            attempt = self.doc.get("attempt", 0) if self.doc.get("attemptStage") == stage.name else 0
            while True:
                self.report(0, currentStage=stage.name, stageResults=self.results,
                            attemptStage=stage.name, attempt=attempt + 1, retryAt=None)
                try:
                    output = stage.run(path, self)
                    if not isinstance(output, dict):
                        raise TypeError("Stage must return a result")
                    break
                except (TemporaryFailure, TimeoutError, ConnectionError):
                    attempt += 1
                    if attempt >= MAX_ATTEMPTS:
                        raise
                    delay = 2 ** (attempt - 1)
                    self.save(retryAt=now() + timedelta(seconds=delay), attempt=attempt)
                    for _ in range(delay * 4):
                        self.check_stop()
                        time.sleep(.25)
                        self.save(attempt=attempt)
            self.results[stage.name] = dict(version=stage.version, output=output, finishedAt=now())
            self.report(100, stageResults=self.results, attempt=0, attemptStage=None)
            self.completed += stage.weight
        audio = self.results.get("extracting_audio", {}).get("output")
        stems = self.results.get("separating_dialogue", {}).get("output")
        transcript = self.results.get('transcribing', {}).get('output')
        self.save(status="ready", currentStage='transcript_ready' if transcript else "stems_ready" if stems else "audio_ready" if audio else "awaiting_audio",
                  transcript=transcript,
                  stems=stems,
                  audio=audio, progress=100,
                  expiresAt=now() + timedelta(hours=settings.file_retention_hours))

    def run(self, prepare):
        try:
            try:
                self.execute(*prepare())
            except (Paused, PyMongoError):
                raise
            except Exception as exc:
                log.warning("Stage %s failed (%s)", self.stage.name, type(exc).__name__)
                self.save(status="failed", currentStage=self.stage.name, retryAt=None,
                          error="Bosqich yakunlanmadi. Faylni tekshiring va qayta urinib ko‘ring.")
        except Paused:
            return
