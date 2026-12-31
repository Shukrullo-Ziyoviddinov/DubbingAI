from datetime import UTC, datetime
from pymongo import ReturnDocument
from starlette.concurrency import run_in_threadpool
from uuid import UUID
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from app.api.access import ensure_device_approved
from app.core.database import collection
from app.schemas.job import Job, JobInput
from app.services.cleanup_service import SCOPE
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/jobs")


@router.post("", status_code=201)
def create(data: JobInput, request: Request, x_device_id: str = Header(default=""), jobs=Depends(collection)) -> Job:
    ensure_device_approved(jobs, x_device_id)
    if data.ttsProvider == 'elevenlabs':
        from app.api.voices import eleven_voices
        available = eleven_voices()
        if not available:
            raise HTTPException(422, 'Admin panelida ElevenLabs ovozlarini faollashtiring.')
        for gender, ids in data.elevenlabsVoices.items():
            if any(vid not in available or available[vid]['gender'] not in (gender, 'unknown') for vid in ids):
                raise HTTPException(422, 'ElevenLabs ovoz tanlovini tekshiring.')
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


@router.get('/{job_id}/translation')
def translation_file(request: Request, doc=Depends(existing)):
    if not doc.get('translation') or doc['status']!='ready':
        raise HTTPException(409,'Tarjima hali tayyor emas')
    path=request.app.state.store.path(doc['jobId'])/'translated/dialogue_uz.json'
    if path.resolve()!=path or not path.is_file():
        raise HTTPException(404,'Tarjima fayli topilmadi')
    return FileResponse(path,media_type='application/json',filename='dialogue_uz.json')


@router.get('/{job_id}/transcript')
def transcript_file(request: Request, doc=Depends(existing)):
    if not doc.get('transcript') or doc['status'] != 'ready':
        raise HTTPException(409, 'Transkripsiya hali tayyor emas')
    path = request.app.state.store.path(doc['jobId'])/'transcripts/transcript.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404,'Transkripsiya fayli topilmadi')
    return FileResponse(path,media_type='application/json',filename='transcript.json')


@router.get('/{job_id}/speakers')
def speakers_file(request: Request, doc=Depends(existing)):
    if not doc.get('speakers') or doc['status'] != 'ready':
        raise HTTPException(409,'Gapiruvchilar hali tayyor emas')
    path=request.app.state.store.path(doc['jobId'])/'transcripts/speakers.json'
    if path.resolve()!=path or not path.is_file():
        raise HTTPException(404,'Fayl topilmadi')
    return FileResponse(path,media_type='application/json',filename='speakers.json')


@router.get('/{job_id}/emotions')
def emotions_file(request: Request, doc=Depends(existing)):
    if not doc.get('emotions') or doc['status'] != 'ready':
        raise HTTPException(409,'Ijro tahlili hali tayyor emas')
    path=request.app.state.store.path(doc['jobId'])/'transcripts/emotions.json'
    if path.resolve()!=path or not path.is_file():
        raise HTTPException(404,'Fayl topilmadi')
    return FileResponse(path,media_type='application/json',filename='emotions.json')


@router.get('/{job_id}/tts')
def tts_manifest(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'tts/manifest.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'TTS natijasi hali tayyor emas')
    return FileResponse(path, media_type='application/json', filename='manifest.json')


@router.get('/{job_id}/tts/{segment_id}')
def tts_segment_audio(segment_id: str, request: Request, doc=Depends(existing)):
    from app.services.tts import SAFE_ID
    if not SAFE_ID.match(segment_id):
        raise HTTPException(422, 'Noto‘g‘ri segment ID')
    path = request.app.state.store.path(doc['jobId']) / 'tts' / f'{segment_id}.wav'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Segment audiosi topilmadi')
    return FileResponse(path, media_type='audio/wav', filename=f'{segment_id}.wav')


@router.post('/{job_id}/tts/retry')
async def retry_tts(request: Request, doc=Depends(existing), jobs=Depends(collection)) -> Job:
    if not (doc.get('stageResults') or {}).get('translating'):
        raise HTTPException(409, 'Avval tarjima bosqichi yakunlanishi kerak')
    stamp = datetime.now(UTC)
    updated = await run_in_threadpool(
        jobs.find_one_and_update,
        {**SCOPE, '_id': doc['_id'], 'status': {'$in': ['ready', 'failed', 'cancelled']},
         'expiresAt': {'$gt': stamp}},
        {'$set': {'status': 'queued', 'currentStage': 'queued', 'queuedAt': stamp,
                  'updatedAt': stamp, 'attempt': 0, 'retryAt': None, 'error': None, 'cancelRequested': False},
         '$unset': {'stageResults.synthesizing_tts': '', 'tts': '', 'stageResults.synchronizing_audio': '', 'sync': '', 'stageResults.mixing_audio': '', 'mix': '', 'stageResults.checking_quality': '', 'qc': '', 'stageResults.exporting_video': '', 'export': '', 'outputFileKey': ''}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        raise HTTPException(409, 'Vazifa holati qayta urinishga mos emas')
    request.app.state.wake.set()
    return read(updated)


@router.get('/{job_id}/sync')
def sync_manifest(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'sync/manifest.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Sinxronizatsiya natijasi hali tayyor emas')
    return FileResponse(path, media_type='application/json', filename='manifest.json')


@router.get('/{job_id}/sync/audio')
def sync_audio(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'sync/dubbed_speech.wav'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Sinxronizatsiya audiosi hali tayyor emas')
    return FileResponse(path, media_type='audio/wav', filename='dubbed_speech.wav')


@router.get('/{job_id}/sync/segments/{segment_id}')
def synced_dialogue_audio(segment_id: str, request: Request, doc=Depends(existing)):
    from app.services.tts import SAFE_ID
    if not SAFE_ID.fullmatch(segment_id):
        raise HTTPException(422, 'Dialog identifikatori noto‘g‘ri')
    path = request.app.state.store.path(doc['jobId']) / 'sync/segments' / f'{segment_id}.wav'
    if doc.get('purgeAt') or path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Dialog ovozi topilmadi')
    return FileResponse(path, media_type='audio/wav', headers={'Cache-Control': 'no-store'})


@router.get('/{job_id}/mix')
def mix_manifest(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'mix/manifest.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Audio mixing natijasi hali tayyor emas')
    return FileResponse(path, media_type='application/json', filename='manifest.json')


@router.get('/{job_id}/mix/audio')
def mix_audio_file(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'mix/dubbed_audio.wav'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Tayyor dublaj audiosi hali tayyor emas')
    return FileResponse(path, media_type='audio/wav', filename='dubbed_audio.wav')


@router.get('/{job_id}/qc')
def qc_report(request: Request, doc=Depends(existing)):
    path = request.app.state.store.path(doc['jobId']) / 'qc/report.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Sifat nazorati hisoboti hali tayyor emas')
    return FileResponse(path, media_type='application/json', filename='report.json')


@router.post("/{job_id}/start")
async def start(request: Request, track: int | None = None, doc=Depends(existing), jobs=Depends(collection)) -> Job:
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
    if doc.get("status") in ("failed", "cancelled"):
        import sqlite3

        db_path = request.app.state.store.path(doc["jobId"]) / "ai_usage.sqlite"
        if db_path.is_file():
            with sqlite3.connect(db_path) as conn:
                conn.execute("DELETE FROM calls WHERE state=?", ("pending",))
                conn.commit()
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
    from app.workers.edit_speech import discard_edits
    discard_edits(request, doc["jobId"])
    request.app.state.store.remove(doc["jobId"])
    jobs.delete_one({**SCOPE, "_id": doc["_id"]})
