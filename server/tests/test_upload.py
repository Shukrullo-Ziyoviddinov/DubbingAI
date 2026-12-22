import subprocess
from unittest.mock import MagicMock
import pytest
from app.core.config import settings
from test_api import client
import main


@pytest.fixture
def setup_job(client):
    db = main.app.state.jobs = MagicMock()
    result = client.post("/api/jobs", json={}).json()
    uid = result["jobId"]
    db.find_one_and_update.return_value = db.insert_one.call_args.args[0]
    store = main.app.state.store
    try:
        yield client, db, "/api/jobs/" + uid + "/upload", store.path(uid) / "input"
    finally:
        store.remove(uid)


@pytest.mark.parametrize("suffix", ["mp4", "mkv", "webm", "mov"])
def test_upload(setup_job, suffix):
    client, db, url, folder = setup_job
    source = folder.parent / ("test." + suffix)
    subprocess.run([settings.ffmpeg_path, "-v", "error", "-f", "lavfi", "-i",
                    "color=size=160x120:duration=1", "-f", "lavfi", "-i", "sine=duration=1",
                    "-c:v", "libvpx-vp9" if suffix == "webm" else "mpeg4", str(source)], check=True)
    name = "Sinov filmi." + suffix
    with source.open("rb") as file:
        res = client.post(url, files={"video": (name, file)})
    assert res.status_code == 200, res.text
    job = res.json()
    assert job["status"] == "uploaded" and job["originalFileName"] == name
    assert job["video"]["width"] == 160 and job["video"]["audioTracks"] == 1
    assert job["durationSeconds"] == pytest.approx(1, abs=.1)
    assert (folder.parent / job["inputFileKey"]).read_bytes() == source.read_bytes()
    assert not (folder / "video.part").exists()


@pytest.mark.parametrize("name", ["broken.mp4", "../bad.mkv", "test.exe"])
def test_rejected(setup_job, name):
    client, db, url, folder = setup_job
    assert client.post(url, files={"video": (name, b"invalid")}).status_code == 422
    assert not list(folder.iterdir())
    assert db.update_one.call_args.args[1]["$set"]["status"] == "failed"


def test_limit(setup_job, monkeypatch):
    client, db, url, folder = setup_job
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    res = client.post(url, files={"video": ("file.mp4", bytes(1024**2+1))})
    assert res.status_code == 413
    assert not list(folder.iterdir())


def test_already_started(setup_job):
    client, db, url, folder = setup_job
    db.find_one_and_update.return_value = None
    assert client.post(url, files={"video": ("file.mp4", b"x")}).status_code == 409
    assert not list(folder.iterdir())


def test_disconnect(setup_job):
    import asyncio
    from uuid import UUID
    from fastapi import HTTPException, Request
    from app.api.upload import upload
    client, db, url, folder = setup_job
    messages = iter([
        {"type": "http.request", "more_body": True,
         "body": b'--x\r\nContent-Disposition: form-data; name="video"; filename="test.mp4"\r\n\r\n12345'},
        {"type": "http.disconnect"},
    ])

    async def receive():
        return next(messages)

    req = Request({"type": "http", "app": main.app,
                   "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}, receive)
    with pytest.raises(HTTPException) as result:
        asyncio.run(upload(UUID(url.split("/")[-2]), req, db))
    assert result.value.status_code == 499
    assert not list(folder.iterdir())
    assert db.update_one.call_args.args[1]["$set"]["status"] == "cancelled"


def test_restart(setup_job):
    client, db, url, folder = setup_job
    (folder / "video.part").write_bytes(b"abc")
    db.find.return_value = [{"jobId": folder.parent.name, "_id": 1}]
    main.recover_uploads(db, main.app.state.store)
    assert not list(folder.iterdir())
    assert db.update_one.call_args.args[1]["$set"]["status"] == "failed"
