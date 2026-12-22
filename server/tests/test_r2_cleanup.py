from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import mongomock
import pytest

import main
from app.services import cleanup_service, storage_service
from app.services.storage_service import R2Storage
from test_api import client


def _fake_s3():
    s3 = MagicMock()
    s3.create_multipart_upload.return_value = {'UploadId': 'up-123'}
    s3.upload_part.side_effect = [{'ETag': '"e1"'}, {'ETag': '"e2"'}, {'ETag': '"e3"'}]
    s3.generate_presigned_url.return_value = 'https://r2.example/signed-url'
    s3.list_multipart_uploads.return_value = {'Uploads': [{'Key': 'jobs/u/input/video.mp4', 'UploadId': 'up-old'}]}
    paginator = MagicMock()
    paginator.paginate.return_value = [{'Contents': [{'Key': 'jobs/u/output/dubbed.mp4'}]}]
    s3.get_paginator.return_value = paginator
    s3.delete_objects.return_value = {}
    return s3


def test_r2_multipart_upload_and_abort_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_service, 'MULTIPART_THRESHOLD', 10)
    monkeypatch.setattr(storage_service, 'MULTIPART_CHUNK', 10)
    monkeypatch.setattr(storage_service.settings, 'r2_bucket_name', 'private-bucket')
    s3 = _fake_s3()
    store = R2Storage(s3=s3)

    uid = '11111111-1111-4111-8111-111111111111'
    big = tmp_path / 'big.mp4'
    big.write_bytes(b'0123456789abcdefghij12345')

    key = store.upload_file(uid, big, 'output/dubbed.mp4', content_type='video/mp4')
    assert key == f'jobs/{uid}/output/dubbed.mp4'
    assert s3.create_multipart_upload.called
    assert s3.upload_part.call_count == 3
    assert s3.complete_multipart_upload.called

    # Failure during upload_part aborts multipart upload
    s3.upload_part.side_effect = RuntimeError('network error')
    with pytest.raises(RuntimeError):
        store.upload_file(uid, big, 'output/dubbed.mp4')
    s3.abort_multipart_upload.assert_called()


def test_r2_presigned_url_and_remove(monkeypatch):
    monkeypatch.setattr(storage_service.settings, 'r2_bucket_name', 'private-bucket')
    s3 = _fake_s3()
    store = R2Storage(s3=s3)
    uid = '22222222-2222-4222-8222-222222222222'
    store.prepare(uid)
    try:
        url = store.download_url(uid, 'dubbed.mp4')
        assert url == 'https://r2.example/signed-url'
        with pytest.raises(ValueError):
            store.download_url(uid, 'secret.txt')
    finally:
        store.remove(uid)
    assert s3.abort_multipart_upload.called
    assert s3.delete_objects.called


def test_download_confirm_and_410_after_cleanup(client):
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={}).json()['jobId']
    root = main.app.state.store.path(uid)
    try:
        (root / 'output').mkdir(exist_ok=True)
        (root / 'output/dubbed.mp4').write_bytes(b'mp4data')
        db.update_one({'jobId': uid}, {'$set': {'status': 'ready'}})

        assert client.get(f'/api/jobs/{uid}/download?format=mp4').status_code == 200
        confirm = client.post(f'/api/jobs/{uid}/download/confirm')
        assert confirm.status_code == 200
        assert confirm.json()['cleaned'] is True
        assert not root.exists()
        assert db.find_one({'jobId': uid})['purgeAt'] is not None
        assert client.get(f'/api/jobs/{uid}/download?format=mp4').status_code == 410
    finally:
        main.app.state.store.remove(uid)


def test_r2_download_redirect_and_url_mode(client, monkeypatch):
    monkeypatch.setattr(storage_service.settings, 'r2_bucket_name', 'private-bucket')
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    s3 = _fake_s3()
    old_store = main.app.state.store
    r2_store = R2Storage(s3=s3)
    main.app.state.store = r2_store
    try:
        uid = client.post('/api/jobs', json={}).json()['jobId']
        db.update_one({'jobId': uid}, {'$set': {'status': 'ready'}})
        resp = client.get(f'/api/jobs/{uid}/download?format=mp4', follow_redirects=False)
        assert resp.status_code == 307
        assert resp.headers['location'] == 'https://r2.example/signed-url'
        url_json = client.get(f'/api/jobs/{uid}/download?format=mp4&mode=url').json()
        assert url_json['url'] == 'https://r2.example/signed-url'
    finally:
        r2_store.remove(uid)
        main.app.state.store = old_store


def test_sweep_sets_purge_at_only_for_expired_inactive_jobs(client):
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid1 = client.post('/api/jobs', json={}).json()['jobId']
    uid2 = client.post('/api/jobs', json={}).json()['jobId']
    store = main.app.state.store
    past = datetime.now(UTC) - timedelta(hours=1)
    try:
        db.update_one({'jobId': uid1}, {'$set': {'status': 'ready', 'expiresAt': past}})
        db.update_one({'jobId': uid2}, {'$set': {'status': 'processing', 'expiresAt': past}})
        cleanup_service.sweep(db, store)
        d1 = db.find_one({'jobId': uid1})
        d2 = db.find_one({'jobId': uid2})
        assert d1['status'] == 'expired' and d1['purgeAt'] is not None
        assert d2['status'] == 'processing' and d2.get('purgeAt') is None
        assert not store.path(uid1).exists()
        assert store.path(uid2).exists()
    finally:
        store.remove(uid1)
        store.remove(uid2)
