"""Speculative local speech on the existing single decoder, never on API threads."""
import asyncio
import json
from collections import OrderedDict
from contextlib import ExitStack
from threading import Event
from time import monotonic
from types import SimpleNamespace

from app.core.logging import log
from app.services.cleanup_service import SCOPE
from app.services.tts import SAFE_ID, _navoiy_line, dialogue_stem_files


def schedule_edit(request, doc, *, segment=None, speaker=None):
    queue = getattr(request.app.state, 'edit_speech', None)
    if queue is None or doc.get('ttsProvider') != 'navoiy' or doc.get('purgeAt'):
        return
    uid = doc['jobId']
    if segment is not None:
        ids = [segment]
    else:
        try:
            path = request.app.state.store.path(uid) / 'translated/dialogue_uz.json'
            lines = json.loads(path.read_text(encoding='utf-8'))['segments']
            ids = [line['id'] for line in lines if not line.get('voiceOverride')
                   and (line.get('speakerIds') or [None])[0] == speaker]
        except (OSError, KeyError, ValueError):
            return
    queue.loop.call_soon_threadsafe(queue.enqueue, uid, ids)


def discard_edits(request, uid):
    queue = getattr(request.app.state, 'edit_speech', None)
    if queue is not None:
        queue.loop.call_soon_threadsafe(queue.discard, uid)


class Superseded(Exception):
    pass


def render_edit(jobs, store, uid, sid, cancelled, stop):
    """Read the latest saved edit. Only the foreground pipeline publishes WAVs."""
    def check():
        if cancelled.is_set() or stop.is_set():
            raise Superseded()

    doc = jobs.find_one({**SCOPE, 'jobId': uid, 'ttsProvider': 'navoiy', 'purgeAt': None,
                         'status': {'$in': ['ready', 'failed', 'cancelled']}},
                        {'voiceAssignments': 1, 'ttsProvider': 1})
    if not doc or not SAFE_ID.fullmatch(sid):
        return
    root = store.path(uid)

    def read(relative):
        path = root / relative
        if path.resolve() != path:
            raise ValueError('Invalid edit path')
        return json.loads(path.read_text(encoding='utf-8'))

    seg = next(s for s in read('translated/dialogue_uz.json')['segments'] if s['id'] == sid)
    perf = next((p for p in read('transcripts/emotions.json')['performances']
                 if p['segmentId'] == sid), None)
    previous = next((p for p in read('tts/manifest.json')['segments'] if p['segmentId'] == sid), {})
    refs = {p.stem: p for p in (root / 'tts/refs').glob('*.wav') if p.resolve() == p}
    if 'default' in refs:
        refs.setdefault('UNKNOWN', refs['default'])
    with ExitStack() as resources:
        ctx = SimpleNamespace(doc=doc, resources=resources, render_stats={}, check_stop=check)
        check()
        _, _, key, render = _navoiy_line(root, ctx, seg, doc.get('voiceAssignments') or {},
                                        perf, refs, dialogue_stem_files(root))
        if previous.get('cacheKey') == key and previous.get('status') == 'done':
            return
        check()
        result = render()
        check()
        return key, result


class EditSpeech:
    """All queue changes happen on the event loop. A newer edit cancels the old take."""
    def __init__(self, wake):
        self.loop = asyncio.get_running_loop()
        self.wake = wake
        self.pending = OrderedDict()
        self.ready = OrderedDict()
        self.active = None

    def enqueue(self, uid, ids):
        for sid in ids:
            key = (uid, sid)
            if self.active and self.active[0] == key:
                self.active[1].set()
            self.ready.pop(key, None)
            self.pending[key] = monotonic() + 0.7
            self.pending.move_to_end(key)
            if len(self.pending) > 512:
                self.pending.popitem(last=False)
        self.wake.set()

    def discard(self, uid):
        if self.active and self.active[0][0] == uid:
            self.active[1].set()
        self.collect(uid)

    def collect(self, uid):
        self.delay()
        ready = {}
        for key in list(self.pending):
            if key[0] == uid:
                del self.pending[key]
        for key in list(self.ready):
            if key[0] == uid:
                ready[key[1]] = self.ready.pop(key)[1]
        return ready

    def delay(self):
        now = monotonic()
        while self.ready and next(iter(self.ready.values()))[0] < now - 1800:
            self.ready.popitem(last=False)
        if self.pending:
            return max(0, next(iter(self.pending.values())) - now)
        return 15

    async def run_one(self, jobs, store, stop):
        key, _ = self.pending.popitem(last=False)
        cancel = Event()
        self.active = key, cancel
        try:
            result = await asyncio.to_thread(render_edit, jobs, store, *key, cancel, stop)
            if result and not cancel.is_set() and not stop.is_set():
                self.ready[key] = (monotonic(), result)
                while len(self.ready) > 128 or sum(len(v[1][1][0]) for v in self.ready.values()) > 48 * 2**20:
                    self.ready.popitem(last=False)
        except Superseded:
            pass
        except Exception as exc:
            log.warning('Local edit preparation skipped (%s)', type(exc).__name__)
        finally:
            self.active = None
