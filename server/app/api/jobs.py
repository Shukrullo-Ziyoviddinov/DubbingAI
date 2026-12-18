"""Future POST /{job_id}/start and /cancel return a queued or cancelled Job."""
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request
from app.core.database import collection
from app.schemas.job import Job, JobInput
from app.services.cleanup_service import SCOPE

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
    return Job.model_validate({key: doc[key] for key in Job.model_fields})


@router.delete("/{job_id}", status_code=204)
def delete(request: Request, doc=Depends(existing), jobs=Depends(collection)):
    if doc["status"] in {"processing", "uploading", "queued"}:
        raise HTTPException(409, "Avval vazifani to‘xtating")
    request.app.state.store.remove(doc["jobId"])
    jobs.delete_one({**SCOPE, "_id": doc["_id"]})
