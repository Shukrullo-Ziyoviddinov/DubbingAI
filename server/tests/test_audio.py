import subprocess
import numpy as np
import soundfile as sf
import pytest
import mongomock
import asyncio

import main
from app.core.config import settings
from app.services import audio_extraction as audio
from app.workers import dubbing_worker as worker
from test_api import client


@pytest.mark.parametrize("layout,channels", [("mono",1), ("stereo",2), ("5.1",6), ("7.1",8)])
def test_tracks(client, monkeypatch, layout, channels):
    monkeypatch.setattr(worker, 'STAGES', tuple(s for s in worker.STAGES if s.name not in ('separating_dialogue','transcribing','detecting_speakers','extracting_frames','analyzing_emotions','translating','assigning_voices','synthesizing_tts','synchronizing_audio','mixing_audio','checking_quality','exporting_video')))
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    store = main.app.state.store
    monkeypatch.setattr(audio, "SEGMENT_SECONDS", 1)
    uid = client.post("/api/jobs", json={}).json()["jobId"]
    url = "/api/jobs/" + uid
    folder = store.path(uid)
    source = folder / "multi.mp4"
    try:
        subprocess.run([settings.ffmpeg_path, "-v", "error", "-f", "lavfi", "-i",
            "color=size=160x120:duration=2.4", "-f","lavfi","-i","sine=frequency=220:duration=2.4",
            "-f","lavfi","-i","sine=frequency=880:sample_rate=48000:duration=2.4",
            "-map","0","-map","1","-map","2","-c:v","mpeg4","-c:a","aac",
            "-channel_layout:a:1",layout,"-ac:a:1",str(channels),
            "-metadata:s:a:1","language=eng",str(source)], check=True)
        with source.open("rb") as video:
            job = client.post(url+"/upload", files={"video":("film.mp4",video)}).json()
        track = job["video"]["tracks"][1]
        assert track["channels"] == channels and track["language"] == "eng"
        assert track["layout"].startswith(layout), track
        assert client.post(url+"/start?track=99").status_code == 422
        assert client.post(url+"/start?track=2").status_code == 200
        worker.process(db, store, worker.claim(db), asyncio.Event())
        result = client.get(url).json()
        assert result["currentStage"] == "audio_ready"
        data = result["audio"]
        assert data["track"]["sampleRate"] == 48000 and data["peak"] > 0
        assert len(data["parts"]) == 3
        samples = np.concatenate([sf.read(folder/"audio"/"original"/p["file"],
                                  dtype="float32")[0] for p in data["parts"]])
        reference = subprocess.check_output([settings.ffmpeg_path, "-v","error","-i",str(source),
                                            "-map","0:2","-f","f32le","pipe:1"])
        assert samples.tobytes() == reference
        assert client.post(url+"/start?track=1").status_code == 200
        worker.process(db, store, worker.claim(db), asyncio.Event())
        assert client.get(url).json()["audio"]["track"]["sampleRate"] == 44100
    finally:
        store.remove(uid)


def test_default_segment_duration(client):
    from types import SimpleNamespace
    store = main.app.state.store
    from uuid import uuid4
    uid = str(uuid4())
    store.prepare(uid)
    folder = store.path(uid)
    path = folder / "input/video.mkv"
    try:
        subprocess.run([settings.ffmpeg_path, "-v", "error", "-f", "lavfi", "-i",
            "sine=sample_rate=16000:duration=601", "-c:a", "flac", str(path)], check=True)
        doc = dict(durationSeconds=601, selectedTrack=0,
                   video={"tracks":[dict(index=0, channels=1, sampleRate=16000)]})
        ctx = SimpleNamespace(doc=doc, check_stop=lambda: None, report=lambda progress: None)
        result = audio.extract(path, ctx)
        assert len(result["parts"]) == 2
        assert result["frames"] == 601 * 16000
        assert result["parts"][1]["startFrame"] == result["parts"][0]["frames"]
    finally:
        store.remove(uid)
