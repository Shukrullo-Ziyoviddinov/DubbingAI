"""Eleven v4 Turbo only. Credentials and paid synthesis stay on the server."""
import base64
import hashlib
import io
import json
import re
import time
import wave
from uuid import uuid4
from datetime import UTC, datetime

import httpx

from app.core.config import ROOT, settings
from app.services.eleven_pronunciation import prepare_text
from app.services.gemini_client import AIError
from app.services.take_selection import select_wav
from app.services.uzbek_dialogue import TAG

MODEL = 'eleven_v4_turbo'
BASE = 'https://api.elevenlabs.io'
VOICE_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
SELECTION = ROOT / 'ai_models' / 'elevenlabs_voices.json'


class ElevenError(AIError):
    pass


def headers():
    key = settings.elevenlabs_api_key.get_secret_value().strip()
    if not key:
        raise ElevenError('Serverda ELEVENLABS_API_KEY sozlanmagan.')
    return {'xi-api-key': key}


def send(client, method, path, **kwargs):
    try:
        for attempt in range(3):
            response = client.request(method, BASE + path, headers=headers(), **kwargs)
            if response.status_code == 200:
                return response
            if response.status_code != 429 or attempt == 2:
                break
            delay = response.headers.get('retry-after', '')
            time.sleep(min(10, int(delay)) if delay.isdecimal() else 2 ** attempt)
    except httpx.HTTPError:
        raise ElevenError('ElevenLabs bilan aloqa uzildi. Kredit sarfini tekshiring.') from None
    errors = {401: 'API kaliti yoki kreditni tekshiring.', 402: 'Kredit yetarli emas.',
              403: 'Kalit ruxsatlari yoki obuna tarifini tekshiring.',
              404: 'Ovoz yoki v4 Turbo modeli mavjud emas.',
              422: 'Ovoz, til yoki v4 Turbo parametrlari qabul qilinmadi.',
              429: 'So‘rov limiti band. Keyinroq qayta urining.'}
    raise ElevenError('ElevenLabs HTTP %s. %s' % (
        response.status_code, errors.get(response.status_code, 'So‘rov bajarilmadi.')))


def enabled_ids():
    if not SELECTION.exists():
        return None
    try:
        ids = json.loads(SELECTION.read_text(encoding='utf8'))['enabled']
        if not isinstance(ids, list) or not all(isinstance(v, str) for v in ids):
            raise ValueError()
        return set(ids)
    except (OSError, ValueError, TypeError, KeyError):
        raise ElevenError('ElevenLabs ovoz sozlamalarini o‘qib bo‘lmadi.') from None


def save_enabled(ids):
    SELECTION.parent.mkdir(exist_ok=True)
    tmp = SELECTION.with_suffix(f'.{uuid4().hex}.tmp')
    tmp.write_text(json.dumps({'enabled': sorted(set(ids))}), encoding='utf8')
    tmp.replace(SELECTION)


def catalog(*, admin=False):
    voices = {}
    params = {'page_size': 100}
    seen = set()
    with httpx.Client(timeout=15) as client:
        while True:
            try:
                data = send(client, 'GET', '/v2/voices', params=params).json()
                for row in data['voices']:
                    vid = row['voice_id']
                    if not VOICE_ID.fullmatch(vid):
                        continue
                    labels = row.get('labels') or {}
                    gender = (labels.get('gender') or 'unknown').lower()
                    if gender not in ('male', 'female'):
                        gender = 'neutral'
                    age = {'young':'young', 'middle_aged':'adult', 'old':'senior'}.get(labels.get('age'), 'unknown')
                    preview = row.get('preview_url') or ''
                    voices[vid] = dict(name=vid, style=row['name'], gender=gender, ageGroup=age,
                                       audioUrl=preview if preview.startswith('https://') else None)
                if not data.get('has_more'):
                    break
                token = data['next_page_token']
                if not token or token in seen:
                    raise ValueError()
                seen.add(token)
                params['next_page_token'] = token
            except (KeyError, ValueError, TypeError, AttributeError):
                raise ElevenError('ElevenLabs ovozlar ro‘yxati to‘liq kelmadi.') from None
    if not voices:
        raise ElevenError('ElevenLabs hisobida ovoz topilmadi.')
    enabled = enabled_ids()
    for vid, voice in voices.items():
        voice['enabled'] = enabled is None or vid in enabled
    return {vid: v for vid, v in voices.items() if admin or v['enabled']}


def cast(speakers, existing, defaults):
    voices = catalog()
    result = {}
    used = set()
    for sp in speakers or [{'id':'UNKNOWN'}]:
        sid = sp['id']
        gender, age = sp.get('gender','unknown'), sp.get('ageGroup','unknown')
        old = (existing or {}).get(sid, {})
        if old.get('voice') in voices and old.get('model') == MODEL:
            result[sid] = old
            used.add(old['voice'])
            continue
        selected = (defaults or {}).get(gender) or []
        pool = [v for v in voices.values() if (not selected or v['name'] in selected)
                and (gender not in ('male','female') or v['gender'] == gender)]
        if not pool:
            raise ElevenError('ElevenLabs hisobidan mos ovoz tanlang (%s).' % gender)
        voice = min(pool, key=lambda v: (v['name'] in used, v['ageGroup'] != age))
        used.add(voice['name'])
        result[sid] = dict(voice=voice['name'], model=MODEL, source='suggested',
                           gender=gender, ageGroup=age, pitchShiftSemitones=0,
                           updatedAt=datetime.now(UTC).isoformat())
    return result


TAGS = {'anger':'angry', 'angry':'angry', 'sadness':'sad', 'sad':'sad',
        'fear':'scared', 'surprise':'surprised', 'joy':'happy', 'excitement':'excited',
        'excited':'excited', 'crying':'crying', 'shouting':'shouts',
        'whispering':'whispers', 'sarcasm':'sarcastic', 'laughing':'laughs'}


def stream_audio(voice, text, check):
    from websockets.sync.client import connect
    from websockets.exceptions import WebSocketException, InvalidStatus

    url = ('wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input'
           f'?model_id={MODEL}&language_code=uz&output_format=pcm_24000')
    audio = bytearray()
    try:
        with connect(url, open_timeout=15, close_timeout=3, max_size=8*1024**2) as ws:
            ws.send(json.dumps({'voices': [voice], 'xi_api_key': headers()['xi-api-key']}))
            check()
            ws.send(json.dumps({'inputs': [dict(voice_id=voice, text=text, new_turn=False)]},
                               ensure_ascii=False))
            ws.send(json.dumps({'close_socket': True}))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                check()
                try:
                    msg = json.loads(ws.recv(timeout=2))
                except TimeoutError:
                    continue
                if not isinstance(msg, dict) or msg.get('error') or msg.get('type') == 'error':
                    raise ElevenError('ElevenLabs v4 Turbo so‘rovni rad etdi. Ovoz, kredit va kalit ruxsatlarini tekshiring.')
                if msg.get('audio'):
                    audio.extend(base64.b64decode(msg['audio'], validate=True))
                if len(audio) > 24*1024**2:
                    raise ElevenError('ElevenLabs dialogi juda uzun.')
                if msg.get('is_final') is True:
                    return bytes(audio)
            raise ElevenError('ElevenLabs javobi tugamadi. Kredit sarfini tekshiring.')
    except InvalidStatus as exc:
        raise ElevenError(f'ElevenLabs v4 Turbo ulanish xatosi (HTTP {exc.response.status_code}).') from None
    except (OSError, WebSocketException, ValueError, TypeError):
        raise ElevenError('ElevenLabs audio oqimi uzildi. Kredit sarfini tekshiring.') from None


def prepare(request):
    if request.model != MODEL or not VOICE_ID.fullmatch(request.voice):
        raise ElevenError('Eleven v4 Turbo uchun ovoz tanlang.')
    perf = request.performance
    expected = TAG.sub('', request.segment['text']).strip()
    if not expected:
        raise ElevenError('ElevenLabs uchun dialog matni bo‘sh.')
    tags = []
    for field in ('delivery', 'emotion'):
        values = perf.get(field) or []
        for value in ([values] if isinstance(values, str) else values):
            tag = TAGS.get(str(value).lower())
            if tag and tag not in tags:
                tags.append(tag)
    expected, pronunciation = prepare_text(expected, request.voice)
    text = ' '.join([f'[{t}]' for t in tags[:2]] + [pronunciation])
    payload = dict(model_id=MODEL, language_code='uz', text=text)
    config = dict(version=1, format='pcm_24000', verification=request.verification,
                  revision=perf.get('takeRevision', 0), payload=payload, target=perf['targetSeconds'],
                  source=perf.get('sourceDelivery', {}))

    def render(attempt):
        request.context.check_stop()
        allowed = enabled_ids()
        if allowed is not None and request.voice not in allowed:
            raise ElevenError('Admin bu ovozni o‘chirgan. Boshqa ElevenLabs ovozini tanlang.')
        # A parallel line can finish after a sibling fails. Retain its paid
        # response until the ordered TTS writer publishes the normal WAV.
        cache = request.root / 'tts' / 'eleven-pending'
        cache.mkdir(exist_ok=True)
        if cache.resolve() != cache:
            raise ElevenError('ElevenLabs kesh papkasini tekshiring.')
        digest = hashlib.sha256(json.dumps([request.segment['id'], request.voice, config],
                                           sort_keys=True).encode()).hexdigest()
        path = cache / (digest + '.pcm')
        hit = path.is_file() and path.resolve() == path
        raw = path.read_bytes() if hit else stream_audio(request.voice, text, request.context.check_stop)
        if len(raw) < 2 or len(raw) % 2 or raw.startswith((b'RIFF', b'ID3')):
            raise ElevenError('ElevenLabs noto‘g‘ri audio format qaytardi.')
        if not hit:
            tmp = cache / (uuid4().hex + '.tmp')
            with tmp.open('xb') as handle:
                handle.write(raw)
            tmp.replace(path)
        out = io.BytesIO()
        with wave.open(out, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', ''))
            wav.writeframes(raw)
        return out.getvalue(), dict(sampleRate=24000, channels=1, frames=len(raw)//2,
                                    durationSeconds=round(len(raw)/48000, 4), inputCharacters=len(text),
                                    pendingAudio=digest)

    def run():
        try:
            wav, meta = select_wav(render, expected, request.verification, perf['targetSeconds'],
                                   config['source'], 1)
        except ValueError:
            raise ElevenError('ElevenLabs ovozini tekshirib bo‘lmadi. Dialogni tekshiring.') from None
        meta.update(provider='elevenlabs', scriptText=request.segment['text'], pronunciationText=pronunciation,
                    takeRevision=config['revision'], speechStyle=tags[:2])
        return wav, meta

    return text, config, run
