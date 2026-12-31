import asyncio
import json
from types import SimpleNamespace

import mongomock
from app.services import navoiy_tts, quality_control as qc, tts
from app.services.cleanup_service import SCOPE
from app.workers import edit_speech
from test_navoiy_tts import _make_wav_bytes, _setup_workspace
from test_qc import _setup_job_dir


def test_edit_render_matches_final_key_without_overwriting_audio(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path)
    path = root / 'input/video.mp4'
    script = root / 'translated/dialogue_uz.json'
    monkeypatch.setattr(tts.settings, 'tts_verification', 'off')
    calls = []

    def render(**kw):
        calls.append((kw['text'], kw['perf']['emotion'] if 'emotion' in kw['perf'] else None))
        return _make_wav_bytes(), {'durationSeconds': .5}

    monkeypatch.setattr(navoiy_tts, 'synthesize_navoiy_segment', render)
    jobs = mongomock.MongoClient().db.jobs
    doc = dict(**SCOPE, jobId='job', status='ready', ttsProvider='navoiy',
               voiceAssignments={s: dict(voice=s, model='navoiy-tts') for s in ('SPK_1','SPK_2')})
    jobs.insert_one(doc)
    ctx = SimpleNamespace(doc=doc, check_stop=lambda: None, report=lambda pct: None)
    tts.synthesize(path, ctx)
    original = (root/'tts/manifest.json').read_bytes()
    data = json.loads(script.read_text())
    data['segments'][0].update(text='Keldik!', manualEdited=True)
    script.write_text(json.dumps(data))

    async def prepare():
        queue = edit_speech.EditSpeech(asyncio.Event())
        queue.enqueue('job', ['seg_001', 'seg_001'])
        assert len(queue.pending) == 1
        await queue.run_one(jobs, SimpleNamespace(path=lambda _: root), asyncio.Event())
        return queue.collect('job')

    ctx.edited_speech = asyncio.run(prepare())
    assert calls[-1] == ('Keldik!', 'excited')
    assert (root/'tts/manifest.json').read_bytes() == original
    result = tts.synthesize(path, ctx)
    assert len(calls) == 3 and result['preparedEditCount'] == 1 and result['cachedCount'] == 1
    data['segments'][0]['text'] = 'To‘xtang!'
    script.write_text(json.dumps(data))
    ctx.edited_speech = asyncio.run(prepare())
    data['segments'][0]['takeRevision'] = 1
    script.write_text(json.dumps(data))
    assert tts.synthesize(path, ctx)['preparedEditCount'] == 0
    assert len(calls) == 5


def test_new_edit_supersedes_running_take(monkeypatch):
    def render(jobs, store, uid, sid, cancel, stop):
        queue = store
        queue.loop.call_soon_threadsafe(queue.enqueue, uid, [sid])
        assert cancel.wait(3)
        return 'stale', (b'old', {})
    monkeypatch.setattr(edit_speech, 'render_edit', render)

    async def scenario():
        q = edit_speech.EditSpeech(asyncio.Event())
        q.enqueue('id', ['s'])
        await q.run_one(None, q, asyncio.Event())
        assert not q.ready and ('id', 's') in q.pending

    asyncio.run(scenario())


def test_qc_reuses_verified_neighbors_and_rechecks_changes(tmp_path, monkeypatch):
    video = _setup_job_dir(tmp_path)
    calls = []
    def verdicts(root, ctx, batch, *args):
        calls.extend(s['id'] for s in batch)
        return {s['id']: qc.QcSegmentVerdict(segmentId=s['id'], pronunciationOk=True,
                                              translationOk=True, emotionMatch=True, issues=[]) for s in batch}
    monkeypatch.setattr(qc, '_ai_qc_batch', verdicts)
    def run():
        return qc.check_quality(video, SimpleNamespace(doc={}, results={}, report=lambda p: None,
                                                       check_stop=lambda: None))
    assert run()['reusedVerdictCount'] == 0
    assert run()['reusedVerdictCount'] == 2
    assert len(calls) == 2
    emotions = tmp_path/'transcripts/emotions.json'
    data = json.loads(emotions.read_text(encoding='utf8'))
    data['performances'][0]['emotion'] = 'excited'
    emotions.write_text(json.dumps(data))
    assert run()['reusedVerdictCount'] == 0
    assert len(calls) == 4
    (tmp_path/'qc/report.json').write_text('broken')
    assert run()['reusedVerdictCount'] == 0


def test_rejected_repair_persists_only_for_same_source(tmp_path, monkeypatch):
    _setup_job_dir(tmp_path)
    calls = []
    def attempt(*args, **kwargs):
        return 'take-1', lambda: (calls.append(True), {'audioWarnings':['clipped']})
    monkeypatch.setattr(qc, 'prepare_take', attempt)
    def run():
        return qc._repair_segment(tmp_path, SimpleNamespace(), {'id':'seg_01'}, None,
                                  'v', 'navoiy-tts', ['pronunciation_issue'])
    assert not run() and not run() and len(calls) == 1
    (tmp_path/'tts/seg_01.wav').write_bytes(_make_wav_bytes())
    assert not run() and len(calls) == 2


def test_only_direct_neighbors_need_new_qc_when_a_take_changes(tmp_path):
    lines = [dict(id=str(i), text='Salom') for i in range(7)]
    sync = {}
    for line in lines:
        sid = line['id']
        path = tmp_path / (sid + '.wav')
        path.write_bytes(_make_wav_bytes())
        sync[sid] = {'file': path.name}
    before = qc._audit_keys(tmp_path, lines, {}, sync)
    (tmp_path / '3.wav').write_bytes(_make_wav_bytes(.75))
    after = qc._audit_keys(tmp_path, lines, {}, sync)
    assert {sid for sid in before if before[sid] != after[sid]} == {'2', '3', '4'}
