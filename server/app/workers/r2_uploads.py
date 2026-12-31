"""Durable R2 transfers for the single-process local dubbing server."""
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.core.logging import log
from app.services.cleanup_service import SCOPE
from app.services.storage_service import transfer_lock


def pending_upload():
    return dict(revision=uuid4().hex, state='pending', due=datetime.now(UTC), attempts=0, done=[])


def _upload(store, uid, relative, mime):
    path = store.path(uid) / relative
    if path.resolve() != path or not path.is_file():
        raise FileNotFoundError('Missing local transfer source')
    store.upload_file(uid, path, relative, content_type=mime)


def transfer_one(jobs, store):
    """Pick one due transfer. Only a verified, current revision can become synced."""
    now = datetime.now(UTC)
    base = {**SCOPE, 'purgeAt': None, 'expiresAt': {'$gt': now},
            'status': {'$nin': ['expired', 'completed']}}
    for field in ('r2Output', 'r2Input'):
        query = {**base, field + '.due': {'$lte': now}}
        if field == 'r2Output':
            query.update(status='ready', outputFileKey='output/dubbed.mp4')
        doc = jobs.find_one(query, {'jobId': 1, 'inputFileKey': 1, field: 1},
                            sort=[(field + '.due', 1)])
        if doc:
            break
    else:
        return False

    uid, task = doc['jobId'], doc[field]
    key = {**SCOPE, '_id': doc['_id'], 'purgeAt': None, field + '.revision': task['revision']}
    with transfer_lock(uid, field):
        # A cleanup or another export may have won the lock since selection.
        if not jobs.find_one({**query, **key}, {'_id': 1}):
            return True
        done = list(task['done'])
        try:
            if field == 'r2Input':
                source = doc['inputFileKey']
                if source not in ('input/video.mp4', 'input/video.mkv', 'input/video.mov', 'input/video.webm'):
                    raise ValueError('Unexpected input file')
                _upload(store, uid, source, 'application/octet-stream')
                done.append(source)
            else:
                media = {'output/dubbed.mp4': 'video/mp4', 'output/dubbed.mp3': 'audio/mpeg'}
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = {pool.submit(_upload, store, uid, name, mime): name
                               for name, mime in media.items() if name not in done}
                    errors = []
                    for future in as_completed(futures):
                        if future.exception() is not None:
                            errors.append(future.exception())
                            continue
                        done.append(futures[future])
                        jobs.update_one(key, {'$set': {field + '.done': list(done)}})
                    if errors:
                        raise errors[0]
                # Publish the manifest only after both media objects are available.
                _upload(store, uid, 'output/manifest.json', 'application/json')
                done.append('output/manifest.json')
        except Exception as exc:
            attempts = task['attempts'] + 1
            delay = min(900, 15 * 2 ** min(attempts - 1, 6))
            task.update(state='retry', attempts=attempts, done=done,
                        due=datetime.now(UTC) + timedelta(seconds=delay))
            log.warning('R2 %s retry in %ds (%s)', field, delay, type(exc).__name__)
        else:
            task.pop('due', None)
            task.update(state='synced', done=done, finishedAt=datetime.now(UTC))
        jobs.update_one(key, {'$set': {field: task}})
    return True


async def consume_uploads(jobs, store, stop, wake):
    while not stop.is_set():
        wake.clear()
        try:
            if await asyncio.to_thread(transfer_one, jobs, store):
                continue
        except Exception as exc:
            log.warning('R2 queue unavailable (%s)', type(exc).__name__)
        try:
            await asyncio.wait_for(wake.wait(), timeout=15)
        except TimeoutError:
            pass
