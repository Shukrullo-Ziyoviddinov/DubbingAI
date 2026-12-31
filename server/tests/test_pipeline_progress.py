from threading import Event

import mongomock
import pytest
from pymongo.errors import AutoReconnect

from app.services.cleanup_service import SCOPE
from app.workers import pipeline


def run_stage(tmp_path, stage, hook=None):
    jobs = mongomock.MongoClient().dubbing.jobs
    doc = {**SCOPE, '_id': 1, 'jobId': 'test', 'status': 'processing',
           'revision': 'first', 'cancelRequested': False}
    jobs.insert_one(doc)
    update = jobs.update_one
    writes = []

    def write(query, changes):
        fields = changes['$set']
        writes.append(fields)
        if hook:
            hook(fields, update)
        return update(query, changes)

    jobs.update_one = write
    worker = pipeline.Pipeline(jobs, doc, Event(), (pipeline.Stage('test', stage),))
    worker.run(lambda: (tmp_path / 'video.mp4', 'first'))
    return jobs.find_one({'_id': 1}), writes


def test_progress_coalesces_bursts_and_saves_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'PROGRESS_INTERVAL', 1000)

    def stage(path, ctx):
        for i in range(90):
            ctx.report(i)
        ctx.report(90, blockHashes=['completed'])
        return {'ok': True}

    doc, writes = run_stage(tmp_path, stage)
    assert len(writes) == 4  # start, durable checkpoint, stage complete, ready
    assert doc['blockHashes'] == ['completed']
    assert doc['stageResults']['test']['progressReports'] == 90
    assert doc['stageResults']['test']['progressWrites'] == 0
    assert doc['progress'] == 100 and doc['status'] == 'ready'


def test_slow_write_does_not_block_or_overtake_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'PROGRESS_INTERVAL', 0)
    started, release = Event(), Event()

    def hook(fields, update):
        if fields.get('stageProgress') == 1:
            started.set()
            assert release.wait(5)

    def stage(path, ctx):
        ctx.report(1)
        assert started.wait(5)
        for n in range(2, 90):
            ctx.report(n)
        release.set()
        return {}

    doc, writes = run_stage(tmp_path, stage, hook)
    assert [w.get('stageProgress') for w in writes] == [0, 1, 100, None]
    assert doc['status'] == 'ready'


def test_cancel_during_background_update_never_publishes_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'PROGRESS_INTERVAL', 0)

    def hook(fields, update):
        if fields.get('stageProgress') == 50:
            update({'_id': 1}, {'$set': {'cancelRequested': True}})

    def stage(path, ctx):
        ctx.report(50)
        return {}

    doc, writes = run_stage(tmp_path, stage, hook)
    assert doc['status'] == 'cancelled'
    assert not any(w.get('status') == 'ready' for w in writes)


def test_background_database_failure_reaches_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'PROGRESS_INTERVAL', 0)

    def hook(fields, update):
        if fields.get('stageProgress') == 25:
            raise AutoReconnect('offline')

    def stage(path, ctx):
        ctx.report(25)
        return {}

    with pytest.raises(AutoReconnect):
        run_stage(tmp_path, stage, hook)


def test_gemini_summary_saved_with_checkpoint_even_on_failure(tmp_path, monkeypatch):
    from app.services import gemini_client

    class FakeClient:
        count = 0

        def __init__(self, workspace, http=None):
            pass

        def generate(self, *args, **kwargs):
            FakeClient.count += 1
            if self.count == 3:
                raise ValueError('invalid response')

        def summary(self):
            return {'requests': self.count}

        def close(self):
            pass

    monkeypatch.setattr(gemini_client, 'GeminiClient', FakeClient)

    def stage(path, ctx):
        for _ in range(3):
            ctx.generate(tmp_path, 'model', {})

    doc, writes = run_stage(tmp_path, stage)
    assert doc['status'] == 'failed' and doc['requests'] == 3
    assert len(writes) == 2
