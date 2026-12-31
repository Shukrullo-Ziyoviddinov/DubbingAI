"""Synchronous Gemini gateway for the single background worker."""
import hashlib
import json
import sqlite3
import threading
import time
from weakref import WeakValueDictionary
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
from decimal import Decimal
from pathlib import Path

import httpx
from app.core.config import ROOT, settings

LOCK = threading.RLock()
_keys = WeakValueDictionary()
_usage_lock = threading.Lock()
_batch = threading.local()
LAST_CALL = 0.0


def ordered_requests(items, perform, check, *, workers=None, completion_order=False):
    """Bound in-flight requests. Indexed consumers may restore order themselves."""
    workers = workers or settings.gemini_parallel_requests
    if workers == 1:
        for item in items:
            check()
            yield perform(item)
        return
    pending = deque()
    stopped = threading.Event()

    def take():
        if not completion_order:
            return pending.popleft().result()
        ready = wait(pending, return_when=FIRST_COMPLETED).done
        future = next(f for f in pending if f in ready)
        pending.remove(future)
        return future.result()

    def run(item):
        _batch.stopped = stopped
        try:
            return perform(item)
        except Exception:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for item in items:
                check()
                pending.append(pool.submit(run, item))
                if len(pending) == workers:
                    yield take()
            while pending:
                check()
                yield take()
        finally:
            stopped.set()
            for future in pending:
                future.cancel()


class AIError(Exception):
    pass


def response_schema(model):
    """Keep provider grammar small, enforce full constraints with local Pydantic."""
    ignored={'title','minimum','maximum','exclusiveMinimum','exclusiveMaximum',
             'minLength','maxLength','minItems','maxItems','additionalProperties'}
    def clean(value):
        if isinstance(value,dict):
            return {key:clean(item) for key,item in value.items() if key not in ignored}
        if isinstance(value,list):
            return [clean(item) for item in value]
        return value
    return clean(model.model_json_schema())


def prices():
    return json.loads((ROOT / 'pricing.json').read_text(encoding='utf-8'))


def cost(model, usage):
    rates = prices()['models'].get(model)
    if rates is None or usage is None:
        return None
    total = Decimal(0)
    for kind, count in usage.items():
        if count < 0:
            raise ValueError('Negative usage')
        if count:
            rate = rates.get(kind)
            if rate is None:
                return None
            total += Decimal(str(count)) * Decimal(str(rate)) / Decimal(1000000)
    return float(total)


def usage_from(data, model):
    u = data.get('usageMetadata')
    if not u or 'promptTokenCount' not in u:
        return None
    cached = u.get('cachedContentTokenCount', 0)
    output = u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0)
    return {'input': max(0, u['promptTokenCount']-cached), 'cached': cached,
            'audio_output' if 'tts' in model else 'output': output}


class GeminiClient:
    def __init__(self, workspace: Path, http=None, sleep=time.sleep):
        self.workspace = workspace
        self.http = http or httpx.Client(timeout=120, follow_redirects=False)
        self.owns_http = http is None
        self.sleep = sleep
        self.db = sqlite3.connect(workspace / 'ai_usage.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, state TEXT, model TEXT, response TEXT, usage TEXT, cost REAL, estimate REAL, audio_seconds REAL)')
        self.db.commit()

    def close(self):
        self.db.close()
        if self.owns_http:
            self.http.close()

    def validate_model(self, model):
        if model not in prices()['models']:
            raise AIError('Model tarifi sozlanmagan')
        secret = settings.gemini_api_key.get_secret_value()
        if not secret:
            raise AIError('GEMINI_API_KEY kiritilmagan')
        try:
            response = self.http.get('https://generativelanguage.googleapis.com/v1beta/models/'+model,
                                     headers={'x-goog-api-key':secret})
            if response.is_error:
                raise AIError('Model akkaunt uchun tekshirilmadi')
            if 'generateContent' not in response.json().get('supportedGenerationMethods',[]):
                raise AIError('Model generateContent ni qo‘llamaydi')
            return True
        except httpx.HTTPError:
            raise AIError('Model tekshiruvida aloqa xatosi') from None

    def summary(self):
        rows = self.db.execute('SELECT state,cost,estimate,audio_seconds FROM calls').fetchall()
        complete = all(state == 'done' and price is not None for state, price, _, _ in rows)
        return dict(actualCost=None,
                    tariffEquivalentCost=sum(r[1] or 0 for r in rows) if complete and rows else None,
                    billingMode='free', knownCost=0,
                    estimatedCost=sum(r[2] or 0 for r in rows) if rows and all(r[2] is not None for r in rows) else None,
                    costComplete=False, requests=len(rows), audioSeconds=sum(r[3] or 0 for r in rows))

    def generate(self, model, payload, estimated_usage=None, audio_seconds=0, check=lambda: None, cache_variant=''):
        global LAST_CALL
        if model not in prices()['models']:
            raise AIError('Model yoki tarif sozlanmagan')
        if audio_seconds < 0:
            raise ValueError('Negative duration')
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
        # Independent readings share the same wire payload, but not the cached response.
        namespace = model + ('\n' + cache_variant if cache_variant else '')
        key = hashlib.sha256((namespace+'\n'+encoded).encode()).hexdigest()
        # Same request waits for its cached result. Independent requests can
        # be in flight together, each using its own thread-local client.
        with LOCK:
            request_lock = _keys.setdefault((self.workspace, key), threading.Lock())
        with request_lock:
            row = self.db.execute('SELECT state,response FROM calls WHERE key=?', (key,)).fetchone()
            if row:
                if row[0] == 'done':
                    return json.loads(row[1])
                raise AIError('Oldingi so‘rov natijasi noma’lum. Avtomatik takrorlanmaydi.')
            if not settings.gemini_free_project_confirmed:
                raise AIError('Google AI Studio loyihasi Free Tier ekanini avval tasdiqlang')
            secret = settings.gemini_api_key.get_secret_value()
            if not secret:
                raise AIError('GEMINI_API_KEY kiritilmagan')
            estimate = cost(model, estimated_usage) if estimated_usage is not None else None
            for attempt in range(3):
                with LOCK:
                    check()
                    self.sleep(max(0, settings.gemini_min_interval_seconds-(time.monotonic()-LAST_CALL)))
                    check()
                    stopped = getattr(_batch, 'stopped', None)
                    if stopped is not None and stopped.is_set():
                        raise AIError('Gemini so‘rovlari to‘xtatildi')
                    if not attempt:
                        self.db.execute('INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)',
                                        (key,'pending',model,None,None,None,estimate,audio_seconds))
                        self.db.commit()
                    LAST_CALL = time.monotonic()
                try:
                    response = self.http.post('https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent',
                        headers={'x-goog-api-key':secret}, json=payload)
                except Exception:
                    # Timeouts may already be billed. Keep the pending record.
                    raise AIError('Gemini javobi olinmadi. So‘rov holati noma’lum.') from None
                if response.status_code == 429:
                    if stopped is not None:
                        stopped.set()
                    self.db.execute('DELETE FROM calls WHERE key=?',(key,))
                    self.db.commit()
                    raise AIError('Gemini bepul limiti tugadi. Keyinroq davom ettiring.')
                if response.status_code in (500, 502, 503, 504) and attempt < 2:
                    self.sleep(3.0 * (attempt + 1))
                    continue
                if response.is_error:
                    if response.status_code in (400,401,403,404,429,500,502,503,504):
                        self.db.execute('DELETE FROM calls WHERE key=?',(key,))
                        self.db.commit()
                    raise AIError('Gemini so‘rovi bajarilmadi (HTTP '+str(response.status_code)+')')
                try:
                    data = response.json()
                    usage = usage_from(data, model)
                    price = cost(model, usage)
                    self.db.execute('UPDATE calls SET state=?,response=?,usage=?,cost=? WHERE key=?',
                        ('done',json.dumps(data),json.dumps(usage),price,key))
                    self.db.commit()
                    return data
                except Exception:
                    raise AIError('Gemini javobi yoki hisobini saqlab bo‘lmadi') from None

    def sync_job(self, jobs, job_id):
        from app.services.cleanup_service import SCOPE
        with _usage_lock:
            info = self.summary()
            jobs.update_one({**SCOPE,'jobId':job_id}, {'$set':{**info}})
