"""Bounded audio transcription with global timestamps and structural QC."""
import base64
import io
import json
from collections import Counter
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pydantic import BaseModel, Field, ConfigDict
from app.core.config import settings
from app.services.gemini_client import response_schema
from app.services.source_audit import audit_source, prepare_audit
from concurrent.futures import ThreadPoolExecutor

WINDOW = 60
CONTEXT = 2


class Segment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=10000)
    language: str = Field(min_length=2, max_length=30)
    uncertain: bool


class Transcript(BaseModel):
    model_config = ConfigDict(extra='forbid')
    language: str
    segments: list[Segment] = Field(max_length=500)
    personNames: list[str] = Field(default_factory=list, max_length=200)


def parse_response(response, duration):
    candidates = response.get('candidates', [])
    if not candidates or candidates[0].get('finishReason') != 'STOP':
        raise ValueError('Incomplete or blocked transcription')
    parts = candidates[0].get('content', {}).get('parts', [])
    result = Transcript.model_validate_json(''.join(p.get('text','') for p in parts if not p.get('thought')))
    cleaned_segments = []
    for segment in result.segments:
        if segment.end < segment.start or not segment.text.strip():
            raise ValueError('Invalid transcription timestamps')
        if segment.start >= duration:
            continue
        if segment.end == segment.start:
            segment.end = min(duration, segment.start + 0.8)
            if segment.end <= segment.start:
                continue
        if segment.end > duration:
            segment.end = duration
        cleaned_segments.append(segment)
    result.segments = cleaned_segments
    result.segments.sort(key=lambda s: (s.start, s.end))
    return result


def gaps(segments, duration):
    intervals = []
    cursor = 0.0
    for segment in sorted(segments, key=lambda s: s['start']):
        if segment['start'] - cursor >= .3:
            intervals.append(dict(start=round(cursor,3), end=segment['start']))
        cursor = max(cursor, segment['end'])
    if duration - cursor >= .3:
        intervals.append(dict(start=round(cursor,3), end=round(duration,3)))
    return intervals


def transcribe(path, context):
    root = path.parent.parent
    target = root/'transcripts'
    target.mkdir(exist_ok=True)
    if target.resolve() != target or target.is_junction():
        raise ValueError('Invalid transcript directory')
    source = context.results['separating_dialogue']['output']
    segments, warnings = [], []
    person_names = set()
    stems = []
    boundary_cues = []
    offset = 0.0
    chunk_count = 0
    model = settings.gemini_transcription_model
    from app.services.gemini_client import ordered_requests

    for part in source['parts']:
        name = part['dialogue']
        if '/' in name or '\\' in name:
            raise ValueError('Invalid stem filename')
        file = root/'stems'/name
        info = sf.info(file)
        duration = info.frames / info.samplerate
        stems.append((file, offset, duration))
        offset += duration

    from app.services.speaker_detection import start_speaker_analysis
    start_speaker_analysis(context, stems)

    def windows():
        for part_no, (file, base, duration) in enumerate(stems):
            with sf.SoundFile(file) as audio:
                hop = WINDOW * audio.samplerate
                for start in range(0, audio.frames, hop):
                    if start and CONTEXT and audio.frames - start < audio.samplerate // 20:
                        # The preceding window already includes this fractional tail.
                        break
                    context.check_stop()
                    context.report(int(65*(part_no+start/audio.frames)/len(source['parts'])))
                    left = max(0,start-CONTEXT*audio.samplerate)
                    right = min(audio.frames,start+hop+CONTEXT*audio.samplerate)
                    audio.seek(left)
                    data = audio.read(right-left,dtype='float32',always_2d=True).mean(axis=1)
                    if not np.isfinite(data).all():
                        raise ValueError('Invalid input audio')
                    # Only exact digital silence is skipped without a speech model.
                    if np.max(np.abs(data)) == 0:
                        continue
                    factor = gcd(16000,audio.samplerate)
                    data = resample_poly(data,16000//factor,audio.samplerate//factor)
                    buffer = io.BytesIO()
                    sf.write(buffer,data,16000,format='WAV',subtype='PCM_16')
                    prompt = ('Transcribe audible speech verbatim in its original language. Do not translate. '
                        'Ignore music and effects. Never invent speech. Return empty segments for no speech. '
                        'Keep brief replies, interruptions, hesitant starts and one-word questions even at '
                        'the edges. Split on speaker changes. Include the whole final word in each interval. '
                        'Split into short utterances. Numeric start/end are seconds relative to this clip, '
                        'not the whole movie. Mark uncertain words/utterances uncertain=true. '
                        'In personNames list only personal names explicitly spoken in this clip, copied '
                        'exactly from the segments without titles. Include standalone names, surnames '
                        'and nicknames. Never infer a name from the role. Use [] when none are heard. '
                        'language must be a BCP-47 language code, or und if unknown. '
                        f'Language hint: {context.doc.get("sourceLanguage","auto")}. Clip duration: {(right-left)/audio.samplerate:.3f}s.')
                    payload = {'contents':[{'role':'user','parts':[{'text':prompt},
                        {'inlineData':{'mimeType':'audio/wav','data':base64.b64encode(buffer.getvalue()).decode()}}]}],
                        'generationConfig':{'responseMimeType':'application/json',
                            'responseJsonSchema':response_schema(Transcript), 'temperature':0}}
                    yield (payload, len(data)/16000, (right-left)/audio.samplerate,
                           left/audio.samplerate, base, duration, start/audio.samplerate,
                           min(duration, (start+hop)/audio.samplerate))

    def recognize(window):
        payload, seconds, clip_length, *timing = window
        response = context.generate(root, model, payload, audio_seconds=seconds)
        return parse_response(response, clip_length), timing

    with ThreadPoolExecutor(max_workers=1) as pool:
        audit_inputs = pool.submit(prepare_audit, root, context, stems, offset)
        for result, (origin, base, duration, low, high) in ordered_requests(windows(), recognize, context.check_stop):
            for name in result.personNames:
                if 2 <= len(name) <= 100 and any(name in s.text for s in result.segments):
                    person_names.add(name)
            for seg in result.segments:
                a,b = origin+seg.start,origin+seg.end
                midpoint = (a+b)/2
                item = seg.model_dump()
                item.update(start=round(base+a,3),end=round(base+min(b,duration),3))
                if item['end'] <= item['start']:
                    continue
                if low <= midpoint < high:
                    segments.append(item)
                elif b - a >= 0.15:
                    boundary_cues.append(item)
            chunk_count += 1
        prepared = audit_inputs.result()
    # The adjacent window may have missed a word or returned a timestamp outside
    # its clip. Only recover cues with no other speech at that position.
    for item in boundary_cues:
        if not any(s['start'] < item['end'] + .08 and s['end'] > item['start'] - .08
                   for s in segments):
            segments.append({**item, 'uncertain': True})
            warnings.append('recovered_boundary_utterance')
    segments.sort(key=lambda s:(s['start'],s['end']))
    unique = []
    for item in segments:
        if unique and item['text'].casefold().strip() == unique[-1]['text'].casefold().strip():
            intersection = min(item['end'], unique[-1]['end']) - item['start']
            shorter = min(item['end'] - item['start'], unique[-1]['end'] - unique[-1]['start'])
            if intersection >= shorter * .6:
                unique[-1]['end'] = max(unique[-1]['end'], item['end'])
                continue
        if unique and item['start'] < unique[-1]['end']:
            warnings.append('overlapping_utterances')
        unique.append(item)
    primary = unique
    unique, audit = audit_source(root, context, stems, primary, offset, person_names, prepared=prepared)
    event_counts = Counter(event['kind'] for event in audit['events'])
    if audit['status'] == 'unavailable':
        warnings.append('source_audit_unavailable')
    warnings.extend(event_counts)
    audit['primarySegments'] = primary
    audit_tmp = target/'source_audit.tmp'
    audit_tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    audit_tmp.replace(target/'source_audit.json')
    unique.sort(key=lambda s: (s['start'], s['end']))
    unique = [dict(id=f'seg_{i:06d}', **s) for i, s in enumerate(unique, 1)]
    languages = Counter(s['language'] for s in unique)
    result = dict(language=languages.most_common(1)[0][0] if languages else 'und',
        durationSeconds=round(offset,3),segments=unique,
        noDialogueIntervals=gaps(unique,offset),
        quality=dict(structuralChecksPassed=True,manualReviewRequired=True,
                     sourceAudit=audit['status'], auditFile='transcripts/source_audit.json',
                     auditCounts=dict(event_counts),
                     uncertainSegments=sum(s['uncertain'] for s in unique),warnings=sorted(set(warnings))),
        note='Gaps indicate no transcribed speech, not verified acoustic silence.', model=model)
    temporary = target/'transcript.tmp'
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(target/'transcript.json')
    return dict(file='transcripts/transcript.json',segmentCount=len(unique),language=result['language'],
                durationSeconds=result['durationSeconds'],quality=result['quality'],chunks=chunk_count)
