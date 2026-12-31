"""Ordered, restartable stages. Results must be small BSON-compatible documents."""
import gc
import sys
import time
import httpx
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
from dataclasses import dataclass
from datetime import datetime, UTC, timedelta
from typing import Callable

from pymongo.errors import PyMongoError
from app.core.config import settings
from app.core.logging import log
from app.services.cleanup_service import SCOPE

MAX_ATTEMPTS = 3
PROGRESS_INTERVAL = 1.0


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
        self._writer = None
        self._pending = None
        self._last_report = 0.0
        self._usage_lock = Lock()
        self._usage = {}
        self._reports = self._writes = 0
        self._shutdown = False

    def _write(self, fields):
        updated = self.jobs.update_one({**self.active, "cancelRequested": False},
            {"$set": {**fields, "updatedAt": now()}})
        if not updated.matched_count:
            raise Paused()

    def save(self, **fields):
        # Never allow an old percentage to overwrite a checkpoint or a terminal state.
        if self._pending is not None:
            self._pending.result()
            self._pending = None
        self._write({**self._usage, **fields})
        self.doc.update(fields)

    def check_stop(self):
        pending = self._pending
        if pending is not None and pending.done():
            pending.result()
        if self.stop.is_set():
            # Only the pipeline owner requeues, after all writers have stopped.
            self._shutdown = True
            raise Paused()

    def generate(self, workspace, model, payload, **usage):
        from app.services.gemini_client import GeminiClient
        client = GeminiClient(workspace, http=getattr(self, '_gemini_http', None))
        try:
            return client.generate(model, payload, check=self.check_stop, **usage)
        finally:
            try:
                # SQLite is durable before generate returns. Fold the latest
                # totals into the next progress write or checkpoint.
                with self._usage_lock:
                    self._usage = client.summary()
            finally:
                client.close()

    def report(self, percent, **checkpoint):
        if not 0 <= percent <= 100:
            raise ValueError("Invalid progress")
        overall = (100 * self.completed + self.stage.weight * percent) // self.total
        fields = dict(stageProgress=percent, progress=min(99, overall))
        if checkpoint or self._writer is None:
            self.save(**fields, **checkpoint)
            self._last_report = time.monotonic()
            return
        self._reports += 1
        self.doc.update(fields)
        # At most one in-flight write, no queue of stale percentages.
        if self._pending is not None:
            if not self._pending.done():
                return
            self._pending.result()
        tick = time.monotonic()
        if tick - self._last_report >= PROGRESS_INTERVAL:
            self._pending = self._writer.submit(self._write, {**self._usage, **fields})
            self._last_report = tick
            self._writes += 1

    def execute(self, path, revision):
        same = revision == self.doc.get("revision")
        previous = self.doc.get("stageResults", {}) if same else {}
        if not same:
            self.save(revision=revision, blockHashes=[], stageResults={}, attempt=0,
                      progress=0, stageProgress=0, retryAt=None)
        for stage in self.stages:
            self.stage = stage
            result = previous.get(stage.name)
            # Recreate file outputs only if audio files are missing or track selection changed.
            if stage.name == "extracting_audio" and result:
                out = result.get("output") or {}
                parts = out.get("parts") or []
                track_idx = (out.get("track") or {}).get("index")
                selected = self.doc.get("selectedTrack")
                root = path.parent.parent
                if (selected is not None and track_idx != selected) or not parts or any(
                    not (root / "audio/original" / p["file"]).is_file() for p in parts
                ):
                    result = None
            if result and result["version"] == stage.version:
                self.results[stage.name] = result
                self.completed += stage.weight
                continue
            # A changed or unfinished stage invalidates all downstream results.
            invalidate = bool(previous)
            previous = {}
            attempt = self.doc.get("attempt", 0) if self.doc.get("attemptStage") == stage.name else 0
            started = time.perf_counter()
            self._reports = self._writes = 0
            self.render_stats = {}
            while True:
                self.report(0, currentStage=stage.name,
                            **({"stageResults": self.results} if invalidate else {}),
                            attemptStage=stage.name, attempt=attempt + 1, retryAt=None)
                invalidate = False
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
                    # The next attempt's mandatory start write checks for
                    # cancellation before calling the stage again.
                    self.check_stop()
            self.results[stage.name] = dict(version=stage.version, output=output, finishedAt=now(),
                                            elapsedSeconds=round(time.perf_counter() - started, 3),
                                            progressReports=self._reports, progressWrites=self._writes)
            if self.render_stats:
                self.results[stage.name]['navoiy'] = self.render_stats
            transfer = {}
            if stage.name == 'exporting_video' and settings.storage_provider == 'r2':
                from app.workers.r2_uploads import pending_upload
                transfer['r2Output'] = pending_upload()
            self.report(100, stageResults=self.results, attempt=0, attemptStage=None, **transfer)
            self.completed += stage.weight
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        audio = self.results.get("extracting_audio", {}).get("output")
        stems = self.results.get("separating_dialogue", {}).get("output")
        transcript = self.results.get('transcribing', {}).get('output')
        speakers = self.results.get('detecting_speakers', {}).get('output')
        frames = self.results.get('extracting_frames', {}).get('output')
        emotions = self.results.get('analyzing_emotions', {}).get('output')
        translation = self.results.get('translating', {}).get('output')
        voices = self.results.get('assigning_voices', {}).get('output')
        tts = self.results.get('synthesizing_tts', {}).get('output')
        sync = self.results.get('synchronizing_audio', {}).get('output')
        mix = self.results.get('mixing_audio', {}).get('output')
        qc = self.results.get('checking_quality', {}).get('output')
        export = self.results.get('exporting_video', {}).get('output')
        self.save(status="ready", currentStage='export_ready' if export else 'qc_ready' if qc else 'mix_ready' if mix else 'sync_ready' if sync else 'tts_ready' if tts else 'voices_ready' if voices else 'translation_ready' if translation else 'emotions_ready' if emotions else 'speakers_ready' if speakers else 'transcript_ready' if transcript else "stems_ready" if stems else "audio_ready" if audio else "awaiting_audio",
                  outputFileKey=export['primaryFile'] if export else None,
                  export=export,
                  qc=qc,
                  mix=mix,
                  sync=sync,
                  tts=tts,
                  translation=translation,
                  emotions=emotions,
                  speakers=speakers,
                  frames=frames,
                  transcript=transcript,
                  stems=stems,
                  audio=audio, progress=100,
                  expiresAt=now() + timedelta(hours=settings.file_retention_hours))

    def run(self, prepare):
        try:
            try:
                with ExitStack() as self.resources:
                    # Share connections across requests, keeping SQLite handles thread-local.
                    self._gemini_http = self.resources.enter_context(httpx.Client(
                        timeout=120, follow_redirects=False, limits=httpx.Limits(keepalive_expiry=60)))
                    self._writer = self.resources.enter_context(
                        ThreadPoolExecutor(max_workers=1, thread_name_prefix='job-progress'))
                    self.execute(*prepare())
            except (Paused, PyMongoError):
                raise
            except Exception as exc:
                from app.services.emotion_analysis import IncompleteEmotionAnalysis
                from app.services.elevenlabs_tts import ElevenError
                log.warning("Stage %s failed (%s)", self.stage.name, type(exc).__name__)
                self.save(status="failed", currentStage=self.stage.name, retryAt=None,
                          error=str(exc) if isinstance(exc, (IncompleteEmotionAnalysis, ElevenError)) else
                          "Bosqich yakunlanmadi. Faylni tekshiring va qayta urinib ko‘ring.")
        except Paused:
            if self._shutdown:
                updated = self.jobs.update_one({**self.active, "cancelRequested": False},
                    {"$set": {**self._usage, "status": "queued", "currentStage": "queued", "updatedAt": now()}})
                if updated.matched_count:
                    return
            self.jobs.update_one({**self.active, "cancelRequested": True}, {"$set": {
                **self._usage, "status": "cancelled", "currentStage": "cancelled",
                "cancelRequested": False, "retryAt": None, "updatedAt": now()}})
            return
