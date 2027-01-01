"""Observable performance analysis, not a claim about a person's internal state."""
import base64
import json
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from app.core.config import settings
from app.services.gemini_client import response_schema
from app.services.eleven_direction import Tone, analysis_prompt, lead_start, breath_candidates
from app.services.speaker_detection import audio_part, read_clip
import soundfile as sf

Emotion = Literal['neutral','happy','fear','anger','surprise','sadness','sarcasm','excitement','unclear']
Delivery = Literal['normal','laughing','crying','shouting','whispering','breathy','staccato']


class Event(BaseModel):
    model_config=ConfigDict(extra='forbid')
    kind: Literal['breath','pause','laugh','sob']
    start: float = Field(ge=0,allow_inf_nan=False)
    end: float = Field(gt=0,allow_inf_nan=False)


class Performance(BaseModel):
    model_config=ConfigDict(extra='forbid')
    segmentId: str
    emotion: Emotion
    delivery: list[Delivery] = Field(min_length=1,max_length=6)
    speed: Literal['slow','normal','fast','variable','unclear']
    intensity: Literal['low','medium','high','variable','unclear']
    events: list[Event] = Field(max_length=100)
    instruction: str = Field(min_length=1,max_length=1000)
    uncertain: bool
    evidence: str = Field(max_length=1000)


class Analysis(BaseModel):
    model_config=ConfigDict(extra='forbid')
    performances: list[Performance] = Field(max_length=12)


class ElevenEvent(Event):
    kind: Literal['breath','pause','laugh','sob','chuckle','giggle','sigh','gasp',
                  'exhale','sniff','throat_clear','cough','hesitation']


class ElevenPerformance(Performance):
    emotion: Tone
    endTone: Tone
    leadSound: Literal['none','noise','unclear','breath','sniff','sigh','gasp']
    delivery: list[Literal['normal','laughing','crying','shouting','whispering','breathy',
                           'staccato','soft','trembling','muttering','firm','hurried',
                           'hesitant','strained','hushed','measured']] = Field(min_length=1,max_length=6)
    events: list[ElevenEvent] = Field(max_length=100)


class ElevenAnalysis(Analysis):
    performances: list[ElevenPerformance] = Field(max_length=12)


class IncompleteEmotionAnalysis(ValueError):
    """Only a safe, locally composed message is exposed to the client."""


def _valid_rows(candidate, expected, row_model=Performance):
    """Salvage unique valid rows, never guess which duplicate is correct."""
    if candidate.get('finishReason') != 'STOP':
        return {}
    text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', [])
                   if not p.get('thought'))
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get('performances'), list):
        return {}
    rows = [row for row in data['performances'] if isinstance(row, dict)
            and isinstance(row.get('segmentId'), str) and row['segmentId'] in expected]
    counts = Counter(row['segmentId'] for row in rows)
    accepted = {}
    for row in rows:
        sid = row['segmentId']
        if counts[sid] == 1:
            try:
                accepted[sid] = row_model.model_validate(row)
            except ValidationError:
                continue
    return accepted


def batches(segments):
    result=[]
    current=[]
    for seg in sorted(segments,key=lambda s:s['start']):
        if seg['end']<=seg['start'] or seg['end']-seg['start']>60:
            raise ValueError('Split invalid or over-60-second utterances before analysis')
        if current and (len(current)>=12 or seg['end']-current[0]['start']>30):
            result.append(current)
            current=[]
        current.append(seg)
    if current:
        result.append(current)
    return result


def validate_result(data,segments,clip_start,clip_end):
    expected={s['id'] for s in segments}
    ids=[p.segmentId for p in data.performances]
    if len(ids)!=len(set(ids)) or set(ids)!=expected:
        raise ValueError('Incomplete or duplicate emotion segment IDs')
    max_dur=clip_end-clip_start
    for performance in data.performances:
        for event in performance.events:
            if event.end<=event.start or event.end>max_dur+2.0:
                raise ValueError('Invalid performance event timestamp')
            if event.end>max_dur:
                event.end=max_dur


def _event_in_turn(event, segment, clip_start, earliest=None):
    """Prefer clip-relative seconds. Accept absolute or turn-relative cues only inside this turn."""
    if event.end <= event.start:
        return None
    start, end = segment['start'], segment['end']
    if earliest is not None and event.kind not in ('pause','hesitation'):
        start = max(clip_start, earliest)
    for origin in ((clip_start,) if earliest is not None else (clip_start, 0.0, start)):
        left = max(start, origin + event.start)
        right = min(end, origin + event.end)
        if right - left >= (event.end - event.start) * 0.5:
            return type(event)(kind=event.kind, start=left - clip_start, end=right - clip_start)
    return None


def analyze(path,context):
    eleven = getattr(context, 'doc', {}).get('ttsProvider') == 'elevenlabs'
    schema = ElevenAnalysis if eleven else Analysis
    root=path.parent.parent
    output=root/'transcripts'
    if output.resolve()!=output or output.is_junction():
        raise ValueError('Invalid analysis directory')
    transcript=json.loads((output/'transcript.json').read_text(encoding='utf-8'))
    if (output/'speakers.json').is_file():
        transcript['segments']=json.loads((output/'speakers.json').read_text(encoding='utf-8'))['segments']
    frames=json.loads((root/'frames/manifest.json').read_text(encoding='utf-8'))
    files=[]
    offset=0.0
    for part in context.results['extracting_audio']['output']['parts']:
        name=part['file']
        if '/' in name or '\\' in name:
            raise ValueError('Invalid original filename')
        original=root/'audio/original'/name
        duration=sf.info(original).duration
        files.append((original,offset,duration))
        offset+=duration
    groups=batches(transcript['segments'])
    if eleven:
        from app.services.take_selection import dialogue_stem_files
        stems = dialogue_stem_files(root)
        turns = sorted(transcript['segments'], key=lambda s:s['start'])
        positions = {s['id']:i for i,s in enumerate(turns)}
    from app.services.gemini_client import ordered_requests
    from app.services.translation import start_first_draft

    def analyze_group(group, depth=0):
        items = []
        start=max(0,group[0]['start']-.5)
        if eleven:
            start = min(start, lead_start(turns, positions[group[0]['id']]))
        end=min(offset,max(s['end'] for s in group)+.5)
        audio=read_clip(files,start,end)
        ids={s['id'] for s in group}
        matching=[f for f in frames['frames'] if any(
            ids.intersection(ref.get('segmentIds',[])) or start<=ref['time']<=end for ref in f['references'])]
        matching=matching[:3]
        parts=[{'text':'Analyze fictional dialogue performance using original audio, transcript and optional frames. '
            'Describe audible delivery and contextual cues, not internal mental health or real identity. '
            'Audio is primary; background music alone does not establish emotion. Visual expressions may belong '
            'to a listener, so do not attribute them to the speaker without evidence. '
            'For EVERY segment return its exact ID. emotion can be unclear. delivery MUST capture audible '
            'shouting, whispering, laughing, crying, breathy, or staccato (word-by-word deliberate emphasis) '
            'whenever present — do not default to normal if vocal energy or articulation clearly shifts. '
            'Mark uncertainty when modalities disagree or speaker is unknown. '
            'For each turn listen for audible breaths before words, hesitations, pauses inside a line, '
            'laughs or sobs. Return these events with seconds RELATIVE TO THIS AUDIO CLIP. '
            'Include the pause after a false start. Only include events belonging to this speaker and turn. '
            'Write concise Uzbek performance instructions preserving audible pace, intensity and pauses. '
            'Do not invent events. Clip start on video timeline: '+str(start)+'. '
            'Dialogue: '+json.dumps(group,ensure_ascii=False)},audio_part(audio)]
        audio_samples = len(audio)
        leads = {}
        if eleven:
            parts[0]['text'] = analysis_prompt(turns, positions, group, start) + parts[0]['text']
            isolated = (read_clip(stems, start, end)
                        if stems and stems[-1][1]+stems[-1][2] >= end else audio)
            for sid, a, b, sample in breath_candidates(isolated, turns, positions, group, start):
                leads[sid] = (a, b)
                audio_samples += len(sample)
                parts.extend([{'text':f'Isolated amplified replay of clip {a}-{b}s before {sid}. '
                               'Classify this replay in leadSound for that ID. Do not repeat it in events. '
                               'Use noise for hiss, effects or syllables, unclear when uncertain. '
                               'This is not a new turn.'}, audio_part(sample)])
        image_files=[]
        for frame in matching:
            image=(root/frame['file']).resolve()
            if not image.is_relative_to((root/'frames').resolve()) or image.suffix.lower()!='.jpg':
                raise ValueError('Invalid image path')
            if image.stat().st_size>settings.frame_max_bytes:
                raise ValueError('Image exceeds configured bound')
            parts.extend([{'text':'Frame reference times: '+json.dumps([r['time'] for r in frame['references']])},
                {'inlineData':{'mimeType':'image/jpeg','data':base64.b64encode(image.read_bytes()).decode()}}])
            image_files.append(frame['file'])
        # Keep the original request byte-for-byte compatible with saved jobs.
        # Repairs use a smaller clip, its own timeline and a distinct cache key.
        if depth:
            required = [s['id'] for s in group]
            parts[0]['text'] = (
                f'Recovery pass {depth}. Return exactly {len(required)} performances, '
                f'one per ID in this order: {json.dumps(required)}. '
                'For ambiguous delivery use unclear and uncertain=true. '
                + parts[0]['text'])
        options = {}
        if depth == 2:
            # A manual retry can renew a failed single-line response. Successful
            # groups and first-pass repairs remain reusable across restarts.
            queued = getattr(context, 'doc', {}).get('queuedAt')
            if queued:
                options['cache_variant'] = 'emotion-repair-' + str(queued)
        response=context.generate(root,settings.gemini_analysis_model,{
            'contents':[{'role':'user','parts':parts}], 'generationConfig':{'temperature':0,
                'responseMimeType':'application/json','responseJsonSchema':response_schema(schema)}},
            audio_seconds=audio_samples/16000, **options)
        candidate=(response.get('candidates') or [{}])[0]
        if candidate.get('finishReason') not in ('STOP', 'MAX_TOKENS'):
            raise IncompleteEmotionAnalysis('Gemini emotsiya tahlilini yakunlamadi.')
        by_id = {s['id']: s for s in group}
        valid = _valid_rows(candidate, by_id, ElevenPerformance if eleven else Performance)
        missing = [s for s in group if s['id'] not in valid]
        for performance in valid.values():
            earliest = lead_start(turns, positions[performance.segmentId]) if eleven else None
            if (eleven and len(performance.events) < 100 and performance.segmentId in leads and not performance.uncertain
                    and performance.leadSound in ('breath','sniff','sigh','gasp')):
                a,b = leads[performance.segmentId]
                if not any(e.start < b and e.end > a for e in performance.events):
                    performance.events.insert(0, ElevenEvent(kind=performance.leadSound, start=a, end=b))
            performance.events = [cue for ev in performance.events
                                  if (cue := _event_in_turn(ev, by_id[performance.segmentId], start, earliest))]
        validate_result(schema(performances=list(valid.values())),
                        [by_id[sid] for sid in valid], start, end)
        for performance in valid.values():
            item=performance.model_dump()
            item['events']=[dict(kind=e.kind,start=round(start+e.start,3),end=round(start+e.end,3)) for e in performance.events]
            if eleven:
                for event in item['events']:
                    if event['start'] < by_id[performance.segmentId]['start']:
                        event['leadIn'] = True
            item['frames']=image_files
            item['manualReviewRequired']=True
            items.append(item)
        if missing:
            if depth >= 2:
                raise IncompleteEmotionAnalysis(
                    f'Gemini {start:.1f} soniya atrofidagi dialog uchun emotsiya tahlilini '
                    'qaytarmadi. Qayta urining.')
            size = 4 if depth == 0 else 1
            for pos in range(0, len(missing), size):
                context.check_stop()
                items.extend(analyze_group(missing[pos:pos+size], depth+1))
        results = {item['segmentId']: item for item in items}
        return [results[s['id']] for s in group]

    def indexed(pair):
        index, group = pair
        return index, analyze_group(group)

    completed = [None] * len(groups)
    workers = settings.gemini_parallel_requests
    requests = ordered_requests(enumerate(groups), indexed, context.check_stop,
                                workers=workers, completion_order=True)
    for count, (index, items) in enumerate(requests, 1):
        completed[index] = items
        context.report(int(100*count/len(groups)))
        # No new emotion requests remain to be submitted once a slot is spare.
        if 0 < len(groups) - count < workers:
            start_first_draft(root, context, [p for batch in completed if batch for p in batch])
    performances = [p for batch in completed for p in batch]
    result=dict(performances=performances,model=settings.gemini_analysis_model,manualReviewRequired=True)
    temporary=output/'emotions.tmp'
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(output/'emotions.json')
    return dict(file='transcripts/emotions.json',segmentCount=len(performances),
                uncertainCount=sum(p['uncertain'] for p in performances),manualReviewRequired=True)
