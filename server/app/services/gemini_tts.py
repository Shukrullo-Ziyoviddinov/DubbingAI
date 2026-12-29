"""Gemini-specific speech prompts, wire format and independent readings."""
import base64
import io
import re
import wave

from app.core.config import settings
from app.services.gemini_prosody import clarity, emphasis, speech_boundaries
from app.services.pronunciation import pronunciation_text
from app.services.take_selection import select_wav
from app.services.uzbek_dialogue import annotated_dialogue, canonical

EMOTION_HINTS = {
    'neutral': 'calm, natural conversational tone',
    'happy': 'warm, cheerful, smiling tone',
    'fear': 'tense, anxious, slightly trembling voice',
    'anger': 'sharp, firm, angry tone',
    'surprise': 'startled, expressive, surprised tone',
    'sadness': 'sorrowful, heavy, subdued tone',
    'sarcasm': 'dry, ironic, subtly mocking tone',
    'excitement': 'energetic, enthusiastic, animated tone',
    'unclear': 'natural balanced tone',
}

DELIVERY_HINTS = {
    'normal': '',
    'laughing': 'speak with natural audible laughter or chuckle woven into the voice',
    'crying': 'speak with tearful, trembling, choked crying emotion',
    'shouting': 'project loudly and forcefully as if shouting in intense emotion',
    'whispering': 'speak very softly in a quiet, intimate whisper',
    'breathy': 'speak with an airy, breathless, urgent vocal quality',
    'staccato': 'articulate each word distinctly and deliberately, word-by-word with crisp separation',
}

SPEED_HINTS = {
    'slow': 'Speak slowly and deliberately.',
    'normal': 'Speak at a natural conversational pace.',
    'fast': 'Speak briskly and energetically.',
    'variable': 'Vary the speaking pace naturally according to the emotion.',
    'unclear': 'Speak at a natural conversational pace.',
}

# Gemini 3.8 reads the transcript verbatim. Only sustained acting belongs in style.
_TONE = {
    'happy': 'warm and happy, smiling through the words',
    'fear': 'frightened, tense with a slight tremble',
    'anger': 'angry, hard edged and emphatic',
    'surprise': 'startled, quick pitch lift then settling',
    'sadness': 'sorrowful, heavy with a falling cadence',
    'sarcasm': 'dryly sarcastic, understated ironic emphasis',
    'excitement': 'excited, animated with bright pitch changes',
}
_DELIVERY = {
    'whispering': 'audible stage whisper, crisp consonants and voiced vowels',
    'shouting': 'controlled projected shout, distinct syllables',
    'crying': 'tearful tremor, catch breath only between phrases',
    'laughing': 'speaking through a chuckle',
    'breathy': 'audibly out of breath',
    'staccato': 'short, sharply stressed beats',
}
_ANNOTATIONS = {
    'xursand': 'happy', "g'amgin": 'sadness', 'jahldor': 'anger', "qo'rqqan": 'fear',
    'hayratda': 'surprise', 'kinoyali': 'sarcasm', 'pichirlab': 'whispering',
    'mehribon': 'tender', 'charchagan': 'tired', 'xotirjam': 'calm',
}
_TONE.update(tender='gentle and affectionate', tired='weary, low energy', calm='calm and composed')


def _take_style(segment, perf):
    emotion = perf.get('emotion')
    delivery = set(perf.get('delivery') or [])
    # Only trust a whole-line acting cue when its words still match the edited script.
    script = segment['text'].strip()
    marked = canonical(annotated_dialogue(script, segment.get('annotatedText', '')))
    match = re.fullmatch(r"\[([a-z']+)\].+\[/\1\]", marked)
    if match and emotion in (None, 'neutral', 'unclear') and not perf.get('uncertain'):
        cue = _ANNOTATIONS.get(match[1])
        if cue == 'whispering':
            delivery.add(cue)
        elif cue:
            emotion = cue
    if 'whispering' in delivery:
        delivery -= {'shouting', 'breathy'}
    if 'crying' in delivery and 'laughing' in delivery:
        delivery.discard('laughing' if emotion in ('sadness', 'fear') else 'crying')
    energy = perf.get('intensity')
    if perf.get('uncertain'):
        delivery -= {'shouting', 'laughing', 'crying'}
        energy = 'low'
    tone = _TONE.get(emotion)
    strength = {'low': 'subtle and restrained', 'high': 'intense and expressive',
                'variable': 'naturally varying intensity'}.get(energy)
    pace = {'fast': 'brisk, precise diction', 'slow': 'slow and deliberate',
            'variable': 'varied conversational pacing'}.get(perf.get('speed'))
    modes = [hint for mode, hint in _DELIVERY.items() if mode in delivery]
    shape = perf.get('contour', {})
    # Express a change of intent in a single reading. Do not splice independent samples.
    tags = re.findall(r"\[([a-z']+)\]([^\[]+)\[/\1\]", marked)
    if len(tags) > 1 and not perf.get('uncertain'):
        first, last = _ANNOTATIONS.get(tags[0][0]), _ANNOTATIONS.get(tags[-1][0])
        if first in _TONE and last in _TONE and first != last and emotion in (None, 'neutral', 'unclear', first, last):
            tone = f"start {_TONE[first].split(',')[0]}, then turn {_TONE[last].split(',')[0]}"
    if shape.get('pitch') and tone:
        tone = tone.replace(', heavy with a falling cadence', '').replace(', quick pitch lift then settling', '')
    rhythm = shape.get('rhythm') if perf.get('speed') not in ('slow', 'fast') else None
    dynamics = [shape.get('volume'), shape.get('pitch'), rhythm]
    if perf.get('uncertain'):
        dynamics = []
    if re.search(r'\w(?:…|\.{3}|—)\s+\w', script):
        dynamics.append('hesitate briefly at the break')
    dense, hard = clarity(script, segment, perf)
    if hard and 'whispering' in delivery:
        # Keep some voicing for names and voiced consonants such as Uzbek G‘.
        modes[0] = 'soft voiced near-whisper with distinct consonants'
    if dense:
        pace = 'steady rhythm, group by clauses, finish every word'
        dynamics = [d for d in dynamics if d != 'accelerating']
    if delivery & {'crying', 'shouting', 'whispering'}:
        dynamics = [d for d in dynamics if d not in ('building in volume', 'softening towards the end')]
        if strength and energy == 'high':
            strength = 'intense feeling, controlled volume'
    diction = 'clear Uzbek diction, articulate names and endings' if hard else None
    cues = [tone, *modes[:2], strength, pace, diction, *dynamics, perf.get('sceneCue')]
    return ', '.join(x for x in cues if x)


def _vocal_events(text, segment, perf):
    """Snap timed cues to a nearby clause or word boundary in the translation."""
    start = float(segment.get('start', 0))
    end = float(segment.get('end', start + 1))
    if end <= start or not text:
        return text
    points = speech_boundaries(text)
    dense, hard = clarity(text, segment, perf)
    dramatic = bool(set(perf.get('delivery', [])) & {'crying', 'shouting', 'whispering'})
    cues = {}
    for event in sorted(perf.get('events') or [], key=lambda e: e['start']):
        kind = event.get('kind')
        if kind not in ('breath', 'pause', 'sob', 'laugh'):
            continue
        left, right = max(start, event['start']), min(end, event['end'])
        if right - left < .09 or (perf.get('uncertain') and kind != 'pause'):
            continue
        ratio = ((left + right) / 2 - start) / (end - start)
        near = [i for i, timing in points.items() if abs(timing - ratio) <= .23]
        if (dense or dramatic or hard) and kind != 'pause':
            near = [i for i in near if i in (0, len(text)) or text[i-1] in ',.!?…;:—']
        if dense and kind == 'pause':
            near = [i for i in near if i and text[i-1] in ',.!?…;:—']
        if not near:
            continue
        def distance(i):
            bonus = .11 if i and text[i-1] in ',.!?…;:' else 0
            return abs(points[i] - ratio) - bonus
        pos = min(near, key=distance)
        if kind == 'pause':
            if pos == len(text) or text[:pos].endswith(('…', '...', '—', '--')):
                continue
            kind = 'long pause' if not dense and right-left >= .85 and end-start >= 4 else 'short pause'
        if pos not in cues or cues[pos].endswith('pause'):
            cues[pos] = kind
    # Keep brief replies clear and avoid stacking effects on dense event tracks.
    budget = min(4, max(1, int((end-start)/1.5)))
    if dense:
        budget = 1
    for pos, tag in reversed(sorted(cues.items())[:budget]):
        text = f'{text[:pos]} <{tag}> {text[pos:].lstrip()}'.strip()
    return text


def decode_tts_audio(response: dict) -> tuple[bytes, dict]:
    """Decode Gemini TTS inlineData into validated 24 kHz mono WAV bytes and metadata."""
    candidate = response.get('candidates', [{}])[0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError('Incomplete TTS response')
    parts = candidate.get('content', {}).get('parts', [])
    inline = next((p['inlineData'] for p in parts if 'inlineData' in p), None)
    if not inline or 'data' not in inline:
        raise ValueError('Missing TTS audio payload')
    raw = base64.b64decode(inline['data'], validate=True)
    mime = inline.get('mimeType', '')
    if mime.startswith('audio/L16') or mime.startswith('audio/pcm'):
        rate = 24000
        for item in mime.split(';')[1:]:
            if item.strip().startswith('rate='):
                rate = int(item.strip().split('=')[1])
        if rate != 24000 or not raw or len(raw) % 2:
            raise ValueError('Unexpected PCM output')
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(raw)
        raw = buffer.getvalue()
    elif not mime.startswith('audio/wav'):
        raise ValueError('Unsupported TTS audio format')
    with wave.open(io.BytesIO(raw), 'rb') as wav:
        frames = wav.getnframes()
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        if not frames or channels != 1:
            raise ValueError('Invalid WAV sample')
    meta = dict(
        sampleRate=sample_rate,
        channels=channels,
        frames=frames,
        durationSeconds=round(frames / sample_rate, 3),
    )
    return raw, meta


def _pause_guidance(events: list[dict], seg_start: float, seg_end: float) -> str:
    duration = max(0.1, seg_end - seg_start)
    notes = []
    for ev in events:
        kind = ev.get('kind')
        if kind not in ('pause', 'breath', 'laugh', 'sob'):
            continue
        rel = max(0.0, ev.get('start', seg_start) - seg_start)
        ev_dur = round(max(0.05, ev.get('end', seg_start) - ev.get('start', seg_start)), 2)
        ratio = rel / duration
        pos = 'at the start' if ratio < 0.25 else ('near the end' if ratio > 0.75 else 'mid-sentence')
        if kind == 'pause':
            notes.append(f'include a brief {ev_dur}s pause {pos}')
        elif kind == 'breath':
            notes.append(f'take a natural breath {pos}')
        elif kind == 'laugh':
            notes.append(f'add a brief natural laugh {pos}')
        elif kind == 'sob':
            notes.append(f'add a brief tearful sob {pos}')
    return '; '.join(notes[:5])


def build_tts_prompt(segment: dict, performance: dict | None, age_group: str = 'unknown') -> str:
    """Build Uzbek dubbing TTS prompt with emotion, delivery, speed, and pause cues."""
    perf = performance or {}
    emotion = perf.get('emotion', 'neutral')
    delivery = [d for d in perf.get('delivery', ['normal']) if d != 'normal']
    speed = perf.get('speed', 'normal')
    instruction = (perf.get('instruction') or '').strip()
    events = perf.get('events') or []
    seg_start = float(segment.get('start', 0.0))
    seg_end = float(segment.get('end', seg_start + 1.0))

    style_parts = ['Speak clearly and naturally in Uzbek (Latin script).']
    if emotion != 'neutral' and emotion in EMOTION_HINTS:
        style_parts.append(f'Tone: {EMOTION_HINTS[emotion]}.')
    if age_group == 'child':
        style_parts.append('Use a young child-like voice.')
    elif age_group == 'senior':
        style_parts.append('Use a mature elderly voice.')
    dense, hard = clarity(segment['text'], segment, perf)
    if 'whispering' in delivery:
        delivery = [mode for mode in delivery if mode not in ('shouting', 'breathy')]
    guarded = {'whispering', 'crying', 'shouting'} & set(delivery)
    delivery_notes = [_DELIVERY[d] if d in guarded else DELIVERY_HINTS[d]
                      for d in delivery if d in DELIVERY_HINTS]
    if 'whispering' in guarded and 'breathy' in perf.get('delivery', []):
        delivery_notes.append('express breathless urgency through rhythm while keeping the words voiced')
    if delivery_notes:
        style_parts.append('Delivery: ' + ', '.join(delivery_notes) + '.')
    if hard:
        style_parts.append('Articulate names and Uzbek word endings clearly.')
    if dense:
        style_parts.append('Use steady phrasing and finish each word before the next clause.')
    elif speed in ('slow', 'fast', 'variable'):
        style_parts.append(SPEED_HINTS[speed])
    intensity = {'low': 'Keep the emotion restrained.', 'high': 'Use strong emotional intensity.',
                 'variable': 'Vary the emotional intensity naturally.'}.get(perf.get('intensity'))
    if intensity:
        style_parts.append('Keep the volume controlled.' if guarded else intensity)
    event_note = _pause_guidance(events, seg_start, seg_end)
    if event_note:
        style_parts.append(event_note + '.')
    if instruction:
        style_parts.append(instruction)
    if perf.get('contour') or perf.get('sceneCue'):
        shape = perf.get('contour', {})
        extra = [shape.get(k) for k in ('volume', 'pitch', 'rhythm')] + [perf.get('sceneCue')]
        if any(extra):
            style_parts.append('Phrasing: ' + ', '.join(x for x in extra if x) + '.')
    style_parts.append('Read ONLY this exact Uzbek text:\n' + segment['text'].strip())
    return ' '.join(style_parts)


def _normalize_uzbek_text(text: str) -> str:
    """Normalize ASCII o'/g' to Uzbek o‘/g‘ so TTS detects Uzbek orthography reliably."""
    text = re.sub(r"([OoGg])['’`ʼʻ´]", r"\1‘", text)
    return text


def build_tts_payload(
    segment: dict,
    performance: dict | None,
    voice: str,
    model: str,
    age_group: str = 'unknown',
) -> tuple[dict, str]:
    """Build model-appropriate TTS request payload (3.x pure text vs 2.5 prompt) and cache key seed."""
    text = _normalize_uzbek_text(segment['text'].strip())
    style = ''
    if model.startswith('gemini-3.8-'):
        style = _take_style(segment, performance or {})
        prompt_seed = _vocal_events(emphasis(text, performance or {}), segment, performance or {})
    elif '3.' in model:
        events = (performance or {}).get('events') or []
        seg_start = float(segment.get('start', 0.0))
        seg_end = float(segment.get('end', seg_start + 1.0))
        dur = max(0.1, seg_end - seg_start)
        if any(e.get('kind') == 'pause' and (e.get('start', seg_start) - seg_start) / dur < 0.25 for e in events):
            text = '<short pause> ' + text
        prompt_seed = text
    else:
        prompt_seed = build_tts_prompt(dict(segment, text=emphasis(segment['text'], performance or {})),
                                       performance, age_group=age_group)

    payload = {
        'contents': [{'parts': [{'text': prompt_seed}]}],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}},
        },
    }
    if style:
        payload['contents'][0]['parts'][0]['speechMetadata'] = {'style': style}
    return payload, prompt_seed


def _lift_quiet_whisper(wav):
    """Apply one bounded gain to the whole line, preserving dynamics and headroom."""
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(wav), dtype='float32')
    peak = float(np.max(np.abs(audio)))
    if peak < .002 or peak >= .85:
        return wav, 0.
    active = audio[np.abs(audio) > peak * .06]
    if len(active) < rate * .02:
        return wav, 0.
    rms = float(np.sqrt(np.mean(active**2)))
    gain = min(2., .85 / peak, .065 / rms)
    if gain <= 1:
        return wav, 0.
    buffer = io.BytesIO()
    sf.write(buffer, audio * gain, rate, format='WAV', subtype='PCM_16')
    return buffer.getvalue(), round(float(20*np.log10(gain)), 2)


def prepare(request):
    segment, perf = request.segment, request.performance
    voice, model = request.voice, request.model
    identity, source = request.verification, perf['sourceDelivery']
    repair = request.repair
    expected = pronunciation_text(segment['text'].strip())
    payload, prompt = build_tts_payload(dict(segment, text=expected,
        annotatedText=pronunciation_text(segment.get('annotatedText') or '')), perf, voice, model, age_group=request.age)
    style = payload['contents'][0]['parts'][0].get('speechMetadata', {}).get('style', '')
    revision = int(segment.get('takeRevision', 0))
    limit = settings.gemini_tts_max_takes
    config = dict(version=1, generation=payload['generationConfig'], verification=identity,
                  maxTakes=limit, revision=revision, sourceDelivery=source,
                  targetSeconds=perf['targetSeconds'])
    if style:
        config['style'] = style
        config['styleVersion'] = 3
        config['emotion'] = perf.get('emotion')
        config['delivery'] = perf.get('delivery')

    def render(attempt):
        # Never put instructions or retry identifiers in the spoken text of a 3.x request.
        body = payload
        if attempt and style:
            # Keep the actor's intent, ease extreme pace and intensity on a failed reading.
            recovery = dict(perf, speed='normal', intensity='medium')
            direction = _take_style(dict(segment, text=expected), recovery) or 'natural conversational tone'
            direction = direction.replace(_DELIVERY['whispering'], 'softly voiced near-whisper')
            direction = direction.replace(_DELIVERY['shouting'], 'firm emphatic projection')
            direction = direction.replace(_DELIVERY['crying'], 'holding back tears')
            retry_text = _normalize_uzbek_text(expected)
            part = dict(text=retry_text, speechMetadata={'style': direction + ', connected phrasing, clear word endings'})
            body = dict(payload, contents=[{'parts': [part]}])
        elif (repair or attempt) and '3.' not in model:
            note = 'Enunciate every Uzbek syllable and word ending clearly. Keep the same emotion. '
            body = dict(payload, contents=[{'parts': [{'text': note + prompt}]}])
        options = {}
        if revision or repair or attempt:
            options['cache_variant'] = f"tts/{segment['id']}/{revision}/{int(repair)}/{attempt}"
        response = request.context.generate(request.root, model, body, **options)
        wav, meta = decode_tts_audio(response)
        meta['speechStyle'] = body['contents'][0]['parts'][0].get('speechMetadata', {}).get('style', '')
        if 'whispering' in perf.get('delivery', []) or 'whisper' in meta['speechStyle']:
            wav, meta['whisperGainDb'] = _lift_quiet_whisper(wav)
        return wav, meta

    def run():
        wav, meta = select_wav(render, expected, identity, perf['targetSeconds'], source, limit)
        meta.update(provider='gemini', scriptText=segment['text'], takeRevision=revision)
        meta['prosody'] = dict(contour=perf.get('contour', {}), sceneCue=perf.get('sceneCue', ''),
                               events=perf.get('events', []))
        return wav, meta

    return prompt, config, run
