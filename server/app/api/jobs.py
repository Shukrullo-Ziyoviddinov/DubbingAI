from datetime import UTC, datetime
from pymongo import ReturnDocument
from starlette.concurrency import run_in_threadpool
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request
from app.core.database import collection
from app.schemas.job import Job, JobInput
from app.services.cleanup_service import SCOPE
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/jobs")


@router.post("", status_code=201)
def create(data: JobInput, request: Request, jobs=Depends(collection)) -> Job:
    job = Job.create(data)
    store = request.app.state.store
    store.prepare(job.jobId)
    try:
        jobs.insert_one({**job.model_dump(), **SCOPE})
    except Exception:
        store.remove(job.jobId)
        raise
    return job


def existing(job_id: UUID, jobs=Depends(collection)):
    doc = jobs.find_one({**SCOPE, "jobId": str(job_id)})
    if not doc:
        raise HTTPException(404, "Vazifa topilmadi")
    return doc


@router.get("/{job_id}")
def read(doc=Depends(existing)) -> Job:
    return Job.model_validate({key: doc[key] for key in Job.model_fields if key in doc})


@router.get('/{job_id}/transcript')
def transcript_file(request: Request, doc=Depends(existing)):
    if not doc.get('transcript') or doc['status'] != 'ready':
        raise HTTPException(409, 'Transkripsiya hali tayyor emas')
    path = request.app.state.store.path(doc['jobId'])/'transcripts/transcript.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404,'Transkripsiya fayli topilmadi')
    return FileResponse(path,media_type='application/json',filename='transcript.json')


@router.post("/{job_id}/start")
async def start(request: Request, track: int | None = None, doc=Depends(existing), jobs=Depends(collection)) -> Job:
    if SCOPE["provider"] != "local":
        raise HTTPException(501, "Navbat faqat lokal fayllar uchun ochiq")
    tracks = (doc.get("video") or {}).get("tracks", [])
    if track is None:
        track = doc.get("selectedTrack")
    if track is None and tracks:
        track = next((t["index"] for t in tracks if t["default"]), tracks[0]["index"])
    if track is not None and not any(t["index"] == track for t in tracks):
        raise HTTPException(422, "Audio trek topilmadi")
    stamp = datetime.now(UTC)
    updated = await run_in_threadpool(jobs.find_one_and_update,
        {**SCOPE, "_id": doc["_id"], "status": {"$in": ["uploaded", "failed", "cancelled", "ready"]},
         "expiresAt": {"$gt": stamp}, "inputFileKey": {"$ne": None}, "video.audioTracks": {"$gt": 0}},
        {"$set": {"status": "queued", "currentStage": "queued", "queuedAt": stamp,
                  "selectedTrack": track, "audio": None,
                  "updatedAt": stamp, "attempt": 0, "retryAt": None, "error": None, "cancelRequested": False}},
        return_document=ReturnDocument.AFTER)
    if not updated:
        raise HTTPException(409, "Yuklangan audio trekli video kerak yoki vazifa allaqachon boshlangan")
    request.app.state.wake.set()
    return read(updated)


@router.post("/{job_id}/cancel")
def cancel(doc=Depends(existing), jobs=Depends(collection)) -> Job:
    key = {**SCOPE, "_id": doc["_id"]}
    updated = jobs.find_one_and_update({**key, "status": "queued"},
        {"$set": {"status": "cancelled", "currentStage": "cancelled", "updatedAt": datetime.now(UTC)}},
        return_document=ReturnDocument.AFTER)
    if not updated:
        updated = jobs.find_one_and_update({**key, "status": "processing"},
            {"$set": {"cancelRequested": True, "updatedAt": datetime.now(UTC)}},
            return_document=ReturnDocument.AFTER)
    if not updated:
        raise HTTPException(409, "Faol vazifa topilmadi")
    return read(updated)


@router.delete("/{job_id}", status_code=204)
def delete(request: Request, doc=Depends(existing), jobs=Depends(collection)):
    if doc["status"] in {"processing", "uploading", "queued"}:
        raise HTTPException(409, "Avval vazifani to‘xtating")
    claimed = jobs.update_one({**SCOPE, "_id": doc["_id"], "status": doc["status"]},
                              {"$set": {"status": "expired"}})
    if not claimed.matched_count:
        raise HTTPException(409, "Vazifa holati o‘zgardi")
    request.app.state.store.remove(doc["jobId"])
    jobs.delete_one({**SCOPE, "_id": doc["_id"]})
