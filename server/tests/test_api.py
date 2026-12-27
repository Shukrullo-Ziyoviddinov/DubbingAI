from datetime import datetime, UTC
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
import main
from app.services.cleanup_service import sweep
from app.utils.file_utils import validate_video


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "connect", lambda app: None)
    # Health and collection dependencies retry independently of the startup hook.
    monkeypatch.setattr(main.settings, "mongodb_uri", type(main.settings.mongodb_uri)(""))
    monkeypatch.setattr(main.settings, "storage_provider", "local")
    monkeypatch.setattr(main.settings, "admin_password", type(main.settings.admin_password)(""))
    monkeypatch.setattr(main.settings, "api_access_token", type(main.settings.api_access_token)(""))
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    for origin, allowed in [(main.settings.frontend_url, True), ("https://example.invalid", False)]:
        res = client.get("/api/health", headers={"Origin": origin})
        assert res.json()["backend"] == "ok"
        assert ("access-control-allow-origin" in res.headers) == allowed
    assert client.post("/api/jobs", json={}).status_code == 503


def test_job(client):
    db = main.app.state.jobs = MagicMock()
    assert client.post("/api/jobs", json={"status": "completed"}).status_code == 422
    result = client.post("/api/jobs", json={})
    assert result.status_code == 201
    doc = db.insert_one.call_args.args[0]
    doc["_id"] = "test"
    db.find_one.return_value = doc
    path = main.app.state.store.path(doc["jobId"])
    url = "/api/jobs/" + doc["jobId"]
    try:
        assert len(list(path.iterdir())) == 8
        assert client.get(url).json() == result.json()
        assert client.delete(url).status_code == 204
        db.delete_one.assert_called_once()
        assert not path.exists()
        db.find_one.return_value = None
        assert client.get(url).status_code == 404
    finally:
        main.app.state.store.remove(doc["jobId"])


def test_cleanup_order():
    db, store = MagicMock(), MagicMock()
    db.find.return_value = [{"_id":1,"jobId":"test","expiresAt":datetime.now(UTC)}]
    store.remove.side_effect = OSError()
    sweep(db, store)
    db.update_one.assert_not_called()
    store.remove.side_effect = None
    sweep(db, store)
    assert "purgeAt" in db.update_one.call_args.args[1]["$set"]


@pytest.mark.parametrize("name,size", [("../film.mp4",1), ("C:\\x.mov",5), ("x.exe",1), ("x.mov",0), ("x.mp4",2**45)])
def test_invalid(name,size):
    with pytest.raises(ValueError):
        validate_video(name,size)


def test_path(client):
    with pytest.raises(ValueError):
        main.app.state.store.remove("../temp")
    assert client.get("/api/jobs/invalid").status_code in (422,503)
