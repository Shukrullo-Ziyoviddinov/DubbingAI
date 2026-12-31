"""One local consumer per server. Prepare the original audio for separation."""
import asyncio
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from app.services.audio_extraction import extract
from app.services.separation_service import separate
from app.services.transcription import transcribe
from app.services.speaker_detection import detect
from app.services.frame_extractor import extract_frames
from app.services.emotion_analysis import analyze
from app.services.translation import translate
from app.services.voice_manager import assign
from app.services.tts import synthesize
from app.services.synchronization import align_speech
from app.services.audio_mixer import mix_audio
from app.services.quality_control import check_quality
from app.services.video_export import export_video
from .pipeline import Pipeline, Stage, now

from pymongo import ReturnDocument
from app.core.logging import log
from app.services.cleanup_service import SCOPE

BLOCK = 64 * 1024**2


def recover(jobs):
    active = {**SCOPE, "status": "processing"}
    jobs.update_many({**active, "cancelRequested": True}, {"$set": {
        "status": "cancelled", "currentStage": "cancelled", "cancelRequested": False, "updatedAt": now()}})
    jobs.update_many(active, {"$set": {"status": "queued", "currentStage": "queued", "updatedAt": now()}})


def claim(jobs):
    return jobs.find_one_and_update({**SCOPE, "status": "queued"},
        {"$set": {"status": "processing", "currentStage": "preparing", "updatedAt": now()}},
        sort=[("queuedAt", 1), ("_id", 1)], return_document=ReturnDocument.AFTER)


def revision(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ino}:{BLOCK}"


def verify(path, context):
    size = context.doc["video"]["sizeBytes"]
    hashes = list(context.doc.get("blockHashes", []))
    offset = min(size, len(hashes) * BLOCK)
    context.report(offset * 100 // size)
    with path.open("rb") as stream:
        stream.seek(offset)
        last = time.monotonic()
        while offset < size:
            digest = hashlib.sha256()
            end = min(size, offset + BLOCK)
            while offset < end:
                context.check_stop()
                data = stream.read(min(end - offset, 1024**2))
                if not data:
                    raise ValueError()
                digest.update(data)
                offset += len(data)
                if time.monotonic() - last >= 1:
                    context.report(offset * 100 // size)
                    last = time.monotonic()
            hashes.append(digest.hexdigest())
            context.report(offset * 100 // size, blockHashes=hashes)
    if revision(path) != context.doc["revision"]:
        raise ValueError()
    return {"bytes": size, "blocks": len(hashes)}


def manifest(path, context):
    doc = context.doc
    checked = context.results["verifying"]["output"]
    hashes = doc["blockHashes"]
    if (revision(path) != doc["revision"] or not doc["video"]["audioTracks"]
            or len(hashes) != (checked["bytes"] + BLOCK - 1) // BLOCK):
        raise ValueError()
    digest = hashlib.sha256(b"".join(bytes.fromhex(h) for h in hashes))
    return {"input": doc["inputFileKey"], "video": doc["video"], "blockSize": BLOCK,
            "blockListSha256": digest.hexdigest()}


def _warm_speech(provider):
    from app.services.speech_verification import get_verifier, verifier_identity
    get_verifier(verifier_identity())
    if provider == 'navoiy':
        from app.services.navoiy_runtime import load_navoiy_tts, prepare_speech_memory
        prepare_speech_memory()
        load_navoiy_tts()


def translate_and_warm(path, context):
    """Overlap local weight loading with translation, preserving dialogue order."""
    from app.core.config import settings

    from threading import Event
    from app.services.tts import render_reviewed_lines
    from app.workers.pipeline import Paused

    provider = context.doc.get('ttsProvider') or settings.tts_provider
    fresh_local = provider == 'navoiy' and not (path.parent.parent/'tts').exists()
    context.early_speech = {}
    finished = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        preload = pool.submit(_warm_speech, provider)
        pending = []

        def enqueue(lines):
            if len(pending) < 3 and not finished.is_set():
                pending.append(pool.submit(render_reviewed_lines, path, context, lines, finished))

        try:
            result = translate(path, context, on_reviewed=enqueue if fresh_local else None)
        finally:
            finished.set()
        for task in [preload, *pending]:
            try:
                task.result()
            except Paused:
                raise
            except Exception as exc:
                # The normal stage can still use its disk cache or retry the
                # missing line with the final voice assignment.
                log.warning('Speech preparation failed (%s)', type(exc).__name__)
    if context.early_speech:
        result['earlySpeechCount'] = len(context.early_speech)
    return result


PREPARATION = (Stage("verifying", verify, weight=99), Stage("manifest", manifest))
STAGES = (*PREPARATION, Stage("extracting_audio", extract, weight=400),
          Stage("separating_dialogue", separate, weight=1500),
          Stage("transcribing", transcribe, weight=500), Stage('extracting_frames',extract_frames,weight=300),
          Stage('detecting_speakers',detect,weight=500),Stage('analyzing_emotions',analyze,weight=500),
          Stage('translating',translate_and_warm,weight=500),Stage('assigning_voices',assign,weight=100),
          Stage('synthesizing_tts',synthesize,version=3,weight=800),Stage('synchronizing_audio',align_speech,weight=500),
          Stage('mixing_audio',mix_audio,weight=400),Stage('checking_quality',check_quality,weight=400),
          Stage('exporting_video',export_video,weight=300))


def process(jobs, store, doc, stop, edited=None):
    def prepare():
        key = doc["inputFileKey"]
        if key not in {f"input/video.{ext}" for ext in ("mov", "mp4", "webm", "mkv")}:
            raise ValueError()
        path = store.path(doc["jobId"]) / key
        if not path.is_file() and hasattr(store, "download_file"):
            path.parent.mkdir(parents=True, exist_ok=True)
            store.download_file(doc["jobId"], key, path)
        if path.resolve() != path or not path.is_file():
            raise ValueError()
        if not path.stat().st_size or path.stat().st_size != doc["video"]["sizeBytes"]:
            raise ValueError()
        return path, revision(path)

    pipeline = Pipeline(jobs, doc, stop, STAGES)
    pipeline.edited_speech = edited or {}
    pipeline.run(prepare)


async def consume(jobs, store, stop, wake, r2_wake=None, edits=None):
    needs_recovery = True
    while not stop.is_set():
        wake.clear()
        delay = 15
        try:
            if needs_recovery:
                await asyncio.to_thread(recover, jobs)
                needs_recovery = False
            doc = await asyncio.to_thread(claim, jobs)
            if doc:
                prepared = edits.collect(doc['jobId']) if edits else {}
                await asyncio.to_thread(process, jobs, store, doc, stop, prepared)
                if r2_wake is not None:
                    r2_wake.set()
                continue
            if edits:
                delay = edits.delay()
                if not delay:
                    await edits.run_one(jobs, store, stop)
                    continue
        except Exception as exc:
            needs_recovery = True
            log.warning("Worker %s", type(exc).__name__)
        try:
            await asyncio.wait_for(wake.wait(), timeout=delay)
        except TimeoutError:
            pass
