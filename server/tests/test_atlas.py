import os
import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.mark.skipif(os.getenv("TEST_ATLAS") != "1", reason="Opt-in Atlas test")
def test_atlas():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["mongodb"] == "connected"
        result = client.post("/api/jobs", json={})
        assert result.status_code == 201
        url = "/api/jobs/" + result.json()["jobId"]
        try:
            assert client.get(url).json()["jobId"] == result.json()["jobId"]
        finally:
            assert client.delete(url).status_code == 204
        assert client.get(url).status_code == 404
