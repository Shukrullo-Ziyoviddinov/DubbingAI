"""Download, presigned R2 redirect, and explicit post-download cleanup confirmation."""
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from pymongo import ReturnDocument

from app.api.jobs import existing
from app.core.database import collection
from app.services.cleanup_service import SCOPE
from app.services.storage_service import R2Storage

router = APIRouter(prefix='/api/jobs')

MEDIA_TYPES = {
    'mp4': ('output/dubbed.mp4', 'video/mp4', 'dubbed.mp4'),
    'mp3': ('output/dubbed.mp3', 'audio/mpeg', 'dubbed.mp3'),
}


@router.get('/{job_id}/export')
def export_manifest(request: Request, doc=Depends(existing)):
    if doc.get('purgeAt') is not None:
        raise HTTPException(410, 'Vaqtinchalik fayllar tozalangan')
    path = request.app.state.store.path(doc['jobId']) / 'output/manifest.json'
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Eksport hisoboti hali tayyor emas')
    return FileResponse(path, media_type='application/json', filename='manifest.json')


@router.get('/{job_id}/download')
def download_file(
    request: Request,
    format: Literal['mp4', 'mp3'] = 'mp4',
    mode: Literal['stream', 'url'] = 'stream',
    doc=Depends(existing),
):
    if doc.get('purgeAt') is not None or doc.get('status') == 'expired':
        raise HTTPException(410, 'Vaqtinchalik fayllar yuklab olingandan so‘ng tozalangan')
    rel, media_type, filename = MEDIA_TYPES[format]
    store = request.app.state.store
    remote = doc.get('r2Output')
    if isinstance(store, R2Storage) and doc.get('status') != 'ready':
        raise HTTPException(409, 'Eksport hali tayyor emas')
    if isinstance(store, R2Storage) and (remote is None or remote.get('state') == 'synced'):
        url = store.download_url(doc['jobId'], filename)
        if mode == 'url':
            return dict(url=url, expiresIn=600, filename=filename)
        return RedirectResponse(url=url, status_code=307, headers={'Cache-Control': 'no-store'})
    path = store.path(doc['jobId']) / rel
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, 'Eksport fayli hali tayyor emas')
    if mode == 'url' and isinstance(store, R2Storage):
        return dict(url=f'{request.url.path}?format={format}', filename=filename,
                    expiresIn=None, source='local')
    return FileResponse(path, media_type=media_type, filename=filename, headers={'Cache-Control': 'no-store'})


@router.post('/{job_id}/download/confirm')
def confirm_download(request: Request, doc=Depends(existing), jobs=Depends(collection)):
    if doc['status'] not in ('ready', 'completed'):
        raise HTTPException(409, 'Vazifa hali yuklab olishga tayyor emas')
    now = datetime.now(UTC)
    if doc.get('purgeAt') is not None:
        return dict(jobId=doc['jobId'], status=doc['status'], cleaned=True, purgeAt=doc['purgeAt'])
    from app.workers.edit_speech import discard_edits
    discard_edits(request, doc['jobId'])
    request.app.state.store.remove(doc['jobId'])
    updated = jobs.find_one_and_update(
        {**SCOPE, '_id': doc['_id'], 'status': {'$in': ['ready', 'completed']}},
        {'$set': {'status': 'completed', 'currentStage': 'completed', 'downloadConfirmedAt': now,
                  'purgeAt': now, 'updatedAt': now}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        raise HTTPException(409, 'Vazifa holati o‘zgardi')
    return dict(jobId=doc['jobId'], status='completed', cleaned=True, purgeAt=now)
