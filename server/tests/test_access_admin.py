import mongomock

import main
from app.core.config import settings
from test_api import client


def test_access_request_admin_approval_and_revoke(client, monkeypatch):
    main._RATE_BUCKETS.clear()
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    monkeypatch.setattr(settings, 'admin_password', type(settings.admin_password)('admin-pass-123'))

    dev = 'device-1111-2222-3333'
    # Unregistered device cannot create job
    assert client.get(f'/api/access/status?deviceId={dev}').json()['status'] == 'unregistered'
    assert client.post('/api/jobs', json={}, headers={'X-Device-Id': dev}).status_code == 403

    # User submits name + phone access request
    req = client.post('/api/access/request', json={'deviceId': dev, 'name': 'Sardor', 'phone': '+998901234567'})
    assert req.status_code == 200 and req.json()['status'] == 'pending'
    assert client.post('/api/jobs', json={}, headers={'X-Device-Id': dev}).status_code == 403

    # Admin login & list
    assert client.post('/api/admin/login', json={'password': 'wrong'}).status_code == 401
    assert client.post('/api/admin/login', json={'password': 'admin-pass-123'}).status_code == 200
    assert client.get('/api/admin/requests', headers={'X-Admin-Password': 'wrong'}).status_code == 401
    items = client.get('/api/admin/requests', headers={'X-Admin-Password': 'admin-pass-123'}).json()['requests']
    assert len(items) == 1 and items[0]['name'] == 'Sardor' and items[0]['phone'] == '+998901234567'

    # Admin approves -> device can create job
    assert client.post(f'/api/admin/requests/{dev}/approve', headers={'X-Admin-Password': 'admin-pass-123'}).status_code == 200
    assert client.get(f'/api/access/status?deviceId={dev}').json()['status'] == 'approved'
    created = client.post('/api/jobs', json={}, headers={'X-Device-Id': dev})
    assert created.status_code == 201
    main.app.state.store.remove(created.json()['jobId'])

    # Admin revokes -> device is blocked again
    assert client.post(f'/api/admin/requests/{dev}/revoke', headers={'X-Admin-Password': 'admin-pass-123'}).status_code == 200
    assert client.post('/api/jobs', json={}, headers={'X-Device-Id': dev}).status_code == 403
    assert db.count_documents({'recordType': 'access_request'}) == 1
