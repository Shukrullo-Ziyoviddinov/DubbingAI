import asyncio
import hashlib
import time
from datetime import timedelta

import mongomock
import pytest
from fastapi.testclient import TestClient

import main
from app.workers import dubbing_worker as worker
from app.services.cleanup_service import SCOPE
from test_api import client


@pytest.fixture
def queue(client, monkeypatch):
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    store = main.app.state.store
    monkeypatch.setattr(worker, "BLOCK", 4)
    monkeypatch.setattr(worker, "STAGES", worker.PREPARATION)
    ids = []

    def create():
        uid = client.post("/api/jobs", json={}).json()["jobId"]
        ids.append(uid)
        path = store.path(uid) / "input/video.mp4"
        path.write_bytes(b"abcdefgh")
        db.update_one({"jobId": uid}, {"$set": {
            "status": "uploaded", "inputFileKey": "input/video.mp4",
            "video": dict(width=160, height=120, codec="mpeg4", audioTracks=1, sizeBytes=8)}})
        return "/api/jobs/" + uid

    yield db, store, create
    for uid in ids:
        store.remove(uid)


def test_fifo_and_rejection(client, queue):
    db, store, create = queue
    a, b = create(), create()
    assert client.post(a+"/start").json()["status"] == "queued"
    assert client.post(a+"/start").status_code == 409
    assert client.delete(a).status_code == 409
    assert client.post(b+"/start").status_code == 200
    doc = worker.claim(db)
    assert a.endswith(doc["jobId"])
    assert client.post(b+"/cancel").json()["status"] == "cancelled"
    assert client.post(a+"/cancel").json()["cancelRequested"]
    worker.process(db, store, doc, asyncio.Event())
    assert client.get(a).json()["status"] == "cancelled"
    assert worker.claim(db) is None


def test_checkpoint_and_restart(client, queue, monkeypatch):
    db, store, create = queue
    url = create()
    client.post(url+"/start")
    doc = worker.claim(db)
    checks = iter([False, True])
    stop = asyncio.Event()
    monkeypatch.setattr(stop, "is_set", lambda: next(checks))
    worker.process(db, store, doc, stop)
    assert client.get(url).json()["stageProgress"] == 50
    assert client.get(url).json()["progress"] == 49
    worker.claim(db)
    worker.recover(db)
    resumed = worker.claim(db)
    assert resumed["blockHashes"] == [hashlib.sha256(b"abcd").hexdigest()]
    worker.process(db, store, resumed, asyncio.Event())
    result = client.get(url).json()
    assert result["status"] == "ready" and result["progress"] == 100
    assert result["outputFileKey"] is None
    assert len(db.find_one(SCOPE)["blockHashes"]) == 2


def test_failure_retry(client, queue):
    db, store, create = queue
    url = create()
    client.post(url+"/start")
    doc = worker.claim(db)
    path = store.path(doc["jobId"]) / doc["inputFileKey"]
    path.write_bytes(b"x")
    worker.process(db, store, doc, asyncio.Event())
    assert client.get(url).json()["status"] == "failed"
    path.write_bytes(b"abcdefgh")
    assert client.post(url+"/start").status_code == 200
    worker.process(db, store, worker.claim(db), asyncio.Event())
    assert client.get(url).json()["status"] == "ready"


def test_expired(client, queue):
    db, _, create = queue
    url = create()
    db.update_one(SCOPE, {"$set": {"expiresAt": worker.now()-timedelta(seconds=1)}})
    assert client.post(url+"/start").status_code == 409


def test_background(monkeypatch):
    monkeypatch.setattr(worker, 'STAGES', tuple(s for s in worker.STAGES if s.name not in ('separating_dialogue','transcribing','detecting_speakers','extracting_frames','analyzing_emotions','translating','assigning_voices','synthesizing_tts','synchronizing_audio','mixing_audio','checking_quality','exporting_video')))
    db = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    monkeypatch.setattr(main, "connect", lambda app: setattr(app.state, "jobs", db))
    monkeypatch.setattr(main.settings, "storage_provider", "local")
    monkeypatch.setattr(main.settings, "admin_password", type(main.settings.admin_password)(""))
    monkeypatch.setattr(main.settings, "api_access_token", type(main.settings.api_access_token)(""))
    with TestClient(main.app) as api:
        uid = api.post("/api/jobs", json={}).json()["jobId"]
        store = main.app.state.store
        try:
            import subprocess
            path = store.path(uid) / "sample.mp4"
            subprocess.run([main.settings.ffmpeg_path, "-v", "error", "-f", "lavfi", "-i",
                            "color=size=160x120:duration=1", "-f", "lavfi", "-i", "sine=duration=1",
                            "-c:v", "mpeg4", str(path)], check=True)
            url = "/api/jobs/" + uid
            with path.open("rb") as video:
                assert api.post(url+"/upload", files={"video": ("sample.mp4",video)}).status_code == 200
            assert api.post(url+"/start").status_code == 200
            for _ in range(100):
                if api.get(url).json()["status"] == "ready":
                    break
                time.sleep(.03)
            result = api.get(url).json()
            assert result["currentStage"] == "audio_ready", result
            assert result["audio"]["frames"] > 0
            assert api.delete(url).status_code == 204
        finally:
            store.remove(uid)


def test_pipeline_retry_limit_and_resume(client, queue, monkeypatch):
    from app.workers import pipeline
    db, store, create = queue
    url = create()
    calls = []
    delays = []
    monkeypatch.setattr(pipeline.time, "sleep", delays.append)

    def flaky(path, context):
        calls.append(context.doc["attempt"])
        if len(calls) <= 3:
            raise pipeline.TemporaryFailure("private information")
        return worker.manifest(path, context)

    monkeypatch.setattr(worker, "STAGES", (worker.STAGES[0], worker.Stage("manifest", flaky)))
    client.post(url+"/start")
    worker.process(db, store, worker.claim(db), asyncio.Event())
    result = client.get(url).json()
    assert result["status"] == "failed" and result["progress"] == 99
    assert calls == [1, 2, 3] and sum(delays) == 3
    assert "private information" not in result["error"]
    prior = db.find_one(SCOPE)["stageResults"]
    assert list(prior) == ["verifying"]

    def forbidden(path, context):
        pytest.fail("completed verification must be skipped")

    monkeypatch.setattr(worker, "STAGES", (worker.Stage("verifying", forbidden, weight=99), worker.STAGES[1]))
    client.post(url+"/start")
    worker.process(db, store, worker.claim(db), asyncio.Event())
    saved = db.find_one(SCOPE)
    assert saved["status"] == "ready" and calls[-1] == 1
    assert saved["stageResults"]["verifying"] == prior["verifying"]
    assert saved["stageResults"]["manifest"]["output"]["input"] == "input/video.mp4"


def test_cancel_during_retry(client, queue, monkeypatch):
    from app.workers import pipeline
    db, store, create = queue
    url = create()
    client.post(url+"/start")

    def flaky(path, context):
        raise TimeoutError()

    monkeypatch.setattr(worker, "STAGES", (worker.Stage("test", flaky),))
    monkeypatch.setattr(pipeline.time, "sleep", lambda delay: client.post(url+"/cancel"))
    worker.process(db, store, worker.claim(db), asyncio.Event())
    assert client.get(url).json()["status"] == "cancelled"


def test_automatic_retry(client, queue, monkeypatch):
    from app.workers import pipeline
    db, store, create = queue
    url = create()
    client.post(url+"/start")

    def transient(path, context):
        if context.doc["attempt"] == 1:
            raise ConnectionError()
        return {"ok": True}

    monkeypatch.setattr(pipeline.time, "sleep", lambda delay: None)
    monkeypatch.setattr(worker, "STAGES", (worker.Stage("test", transient),))
    worker.process(db, store, worker.claim(db), asyncio.Event())
    assert db.find_one(SCOPE)["stageResults"]["test"]["output"]["ok"]
