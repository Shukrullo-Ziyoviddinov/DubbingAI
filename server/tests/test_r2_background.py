from collections import Counter, defaultdict, deque
from datetime import UTC, datetime, timedelta
from threading import Barrier, Event, Thread
from unittest.mock import MagicMock

import mongomock
import pytest

import main
from app.core.config import settings
from app.services.storage_service import R2Storage
from app.services.video_export import export_video
from app.workers.pipeline import Pipeline, Stage
from app.workers.r2_uploads import pending_upload, transfer_one
from test_api import client
from test_export import _make_dubbed_wav, _make_sample_video


@pytest.fixture
def cloud(client, monkeypatch, tmp_path):
    # Parallel download checks should not consume other test servers' quota.
    monkeypatch.setattr(main, '_RATE_BUCKETS', defaultdict(deque))
    monkeypatch.setattr(settings, 'temp_dir', tmp_path)
    monkeypatch.setattr(settings, 'storage_provider', 'r2')
    db = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    store = R2Storage(s3=MagicMock())
    store.s3.generate_presigned_url.return_value = 'https://example.invalid/signed'
    monkeypatch.setattr(main.app.state, 'store', store)
    monkeypatch.setattr(main.app.state, 'jobs', db)
    uid = client.post('/api/jobs', json={}).json()['jobId']
    return db, store, uid


def test_local_upload_and_export_do_not_wait_for_r2(client, cloud, tmp_path):
    db, store, uid = cloud
    base = '/api/jobs/' + uid
    sample = tmp_path / 'source.mp4'
    _make_sample_video(sample)
    with sample.open('rb') as video:
        response = client.post(base + '/upload', files={'video': ('clip.mp4', video)})
    assert response.status_code == 200
    assert response.json()['r2Input']['state'] == 'pending'
    store.s3.put_object.assert_not_called()
    assert client.get(base + '/download', follow_redirects=False).status_code == 409
    assert client.post(base + '/start').status_code == 200
    assert transfer_one(db, store)
    assert db.find_one()['r2Input']['state'] == 'synced'
    root = store.path(uid)
    (root / 'mix').mkdir()
    _make_dubbed_wav(root / 'mix/dubbed_audio.wav')
    db.update_one({}, {'$set': {'status': 'processing'}})
    pipeline = Pipeline(db, db.find_one(), Event(), (Stage('exporting_video', export_video),))
    pipeline.run(lambda: (root / 'input/video.mp4', 'revision'))
    assert db.find_one()['status'] == 'ready'
    assert db.find_one()['r2Output']['state'] == 'pending'
    assert store.s3.put_object.call_count == 1

    # Both files must be usable even while a slow cloud transfer is in flight.
    started, release = Event(), Event()
    parallel = Barrier(2, timeout=5)
    uploaded = []

    def upload(**kwargs):
        if not kwargs['Key'].endswith('manifest.json'):
            parallel.wait()
            started.set()
            assert release.wait(10)
        uploaded.append(kwargs['Key'])

    store.s3.put_object.side_effect = upload
    worker = Thread(target=transfer_one, args=(db, store))
    worker.start()
    try:
        assert started.wait(10)
        for ext in ('mp4', 'mp3'):
            data = (root / f'output/dubbed.{ext}').read_bytes()
            url = client.get(base + f'/download?format={ext}&mode=url').json()['url']
            assert client.get(url).content == data
            partial = client.get(url, headers={'Range': 'bytes=0-15'})
            assert partial.status_code == 206 and partial.content == data[:16]
    finally:
        release.set()
        worker.join(10)
    assert db.find_one()['r2Output']['state'] == 'synced'
    assert uploaded[-1].endswith('manifest.json')
    assert client.get(base + '/download', follow_redirects=False).status_code == 307
    assert not transfer_one(db, store)


def test_retry_preserves_local_result_and_resumes_only_missing_files(client, cloud):
    db, store, uid = cloud
    root = store.path(uid)
    for name in ('dubbed.mp4', 'dubbed.mp3', 'manifest.json'):
        (root / 'output' / name).write_bytes(b'local')
    db.update_one({}, {'$set': {'status': 'ready', 'outputFileKey': 'output/dubbed.mp4',
                                'r2Output': pending_upload()}})
    calls = Counter()

    def send(**kwargs):
        name = kwargs['Key'].split('/')[-1]
        calls[name] += 1
        if name == 'dubbed.mp4' and calls[name] == 1:
            raise OSError('offline')

    store.s3.put_object.side_effect = send
    assert transfer_one(db, store)
    assert db.find_one()['r2Output']['state'] == 'retry'
    assert db.find_one()['status'] == 'ready'
    assert client.get(f'/api/jobs/{uid}/download').content == b'local'
    assert not transfer_one(db, store)
    db.update_one({}, {'$set': {'r2Output.due': datetime.now(UTC) - timedelta(seconds=1)}})
    assert transfer_one(db, R2Storage(s3=store.s3))
    assert calls == {'dubbed.mp4': 2, 'dubbed.mp3': 1, 'manifest.json': 1}
    assert db.find_one()['r2Output']['state'] == 'synced'


def test_cleanup_excludes_pending_transfers(cloud):
    db, store, uid = cloud
    db.update_one({}, {'$set': {'r2Input': pending_upload(), 'purgeAt': datetime.now(UTC)}})
    assert not transfer_one(db, store)
    store.s3.put_object.assert_not_called()
