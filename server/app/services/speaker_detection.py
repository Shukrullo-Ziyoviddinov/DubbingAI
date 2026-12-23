"""Gemini diarization with job-local reference voices and explicit uncertainty."""
import base64
import io
import json
from math import gcd
from typing import Literal

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pydantic import BaseModel, Field, ConfigDict
from app.core.config import settings
from app.services.gemini_client import response_schema


class Voice(BaseModel):
    model_config = ConfigDict(extra='forbid')
    label: str = Field(min_length=1,max_length=60)
    description: str = Field(max_length=500)
    gender: Literal['female','male','unknown'] = 'unknown'
    ageGroup: Literal['child','young','adult','senior','unknown'] = 'unknown'


class Turn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    start: float = Field(ge=0,allow_inf_nan=False)
    end: float = Field(gt=0,allow_inf_nan=False)
    label: str
    uncertain: bool


class Diarization(BaseModel):
    model_config = ConfigDict(extra='forbid')
    voices: list[Voice] = Field(max_length=30)
    turns: list[Turn] = Field(max_length=500)


def audio_part(samples):
    stream=io.BytesIO()
    sf.write(stream,samples,16000,format='WAV',subtype='PCM_16')
    return {'inlineData':{'mimeType':'audio/wav','data':base64.b64encode(stream.getvalue()).decode()}}


def read_clip(files,start,end):
    blocks=[]
    for path,offset,duration in files:
        a,b=max(start,offset),min(end,offset+duration)
        if b<=a:
            continue
        with sf.SoundFile(path) as audio:
            first=round((a-offset)*audio.samplerate)
            audio.seek(first)
            data=audio.read(round((b-a)*audio.samplerate),dtype='float32',always_2d=True).mean(axis=1)
            factor=gcd(16000,audio.samplerate)
            blocks.append(resample_poly(data,16000//factor,audio.samplerate//factor))
    if not blocks:
        raise ValueError('Empty voice sample')
    samples=np.concatenate(blocks)
    if not np.isfinite(samples).all():
        raise ValueError('Invalid voice sample')
    return samples


def integrate(result,registry,turns,offset,duration):
    labels=[v.label for v in result.voices]
    if len(labels)!=len(set(labels)):
        raise ValueError('Duplicate voice labels')
    declared=set(labels)|set(registry)|{'UNKNOWN'}
    mapping={key:key for key in registry}
    mapping['UNKNOWN']=None
    # Validate the entire response before mutating the registry.
    for turn in result.turns:
        if turn.end<=turn.start or turn.end>duration+.1 or turn.label not in declared:
            raise ValueError('Invalid speaker turn')
    for voice in result.voices:
        if voice.label not in registry and any(t.label==voice.label and not t.uncertain for t in result.turns):
            identity=f'SPEAKER_{len(registry)+1:02d}'
            mapping[voice.label]=identity
            first=next(t for t in result.turns if t.label==voice.label and not t.uncertain)
            registry[identity]=dict(id=identity,name=f'Personaj {len(registry)+1}',
                gender=voice.gender,ageGroup=voice.ageGroup,
                description=voice.description,reference=dict(start=offset+first.start,end=offset+min(first.end,first.start+3)))
    for turn in result.turns:
        turns.append(dict(start=round(offset+turn.start,3),end=round(offset+min(duration,turn.end),3),
                          speakerId=None if turn.uncertain else mapping.get(turn.label),uncertain=turn.uncertain))


def detect(path,context):
    root=path.parent.parent
    target=root/'transcripts'
    if target.resolve()!=target or target.is_junction():
        raise ValueError('Invalid workspace')
    transcript=json.loads((target/'transcript.json').read_text(encoding='utf-8'))
    files=[]
    total=0.0
    for part in context.results['separating_dialogue']['output']['parts']:
        name=part['dialogue']
        if '/' in name or '\\' in name:
            raise ValueError('Invalid voice filename')
        file=root/'stems'/name
        info=sf.info(file)
        files.append((file,total,info.duration))
        total+=info.duration
    registry,turns={},[]
    for start in range(0,int(np.ceil(total)),60):
        context.check_stop()
        context.report(int(100*start/max(total,1)))
        end=min(total,start+60)
        if not any(s['start']<end and s['end']>start for s in transcript['segments']):
            continue
        if len(registry)>30:
            raise ValueError('More than 30 reference voices require manual grouping')
        parts=[{'text':'Audio diarization only. Identify anonymous voices, never real people. '
            'Use existing SPEAKER IDs by comparing the labelled reference clips. New distinct voices use NEW_1 etc. '
            'For each new voice, classify gender (female, male, unknown) and approximate ageGroup '
            '(child for under 10 years old, young for teen/young adult, adult for middle-aged, senior for elderly, unknown) '
            'using audible vocal pitch/timbre and optional video frames. '
            'Voice descriptions must cover audible pitch, timbre, pace and accent only. Do not infer sensitive traits. '
            'UNKNOWN or uncertain=true if ambiguous. Return turns ONLY for the final MAIN clip. '
            'start/end are seconds relative to MAIN. Preserve overlapping turns for simultaneous speech. '
            'Do not force a match based on text, emotion or a character name. Return all new voice descriptions. '
            'Existing IDs: '+json.dumps(list(registry))}]
        frames_manifest=root/'frames/manifest.json'
        if frames_manifest.is_file():
            frames_data=json.loads(frames_manifest.read_text(encoding='utf-8'))
            win_frames=[f for f in frames_data.get('frames',[]) if any(start<=r['time']<=end for r in f.get('references',[]))][:8]
            for frame in win_frames:
                img=(root/frame['file']).resolve()
                if img.is_file() and img.is_relative_to((root/'frames').resolve()) and img.stat().st_size<=settings.frame_max_bytes:
                    ref_times=[r['time'] for r in frame.get('references',[]) if start<=r['time']<=end]
                    if ref_times:
                        parts.append({'text':f'FRAME {ref_times[0]-start:.1f}s'})
                    parts.append({'inlineData':{'mimeType':'image/jpeg','data':base64.b64encode(img.read_bytes()).decode()}})
        seconds=end-start
        for identity,voice in registry.items():
            ref=voice['reference']
            clip=read_clip(files,ref['start'],ref['end'])
            parts.extend([{'text':'REFERENCE '+identity},audio_part(clip)])
            seconds+=len(clip)/16000
        parts.extend([{'text':'MAIN clip'},audio_part(read_clip(files,start,end))])
        payload={'contents':[{'role':'user','parts':parts}], 'generationConfig':{
            'temperature':0,'responseMimeType':'application/json','responseJsonSchema':response_schema(Diarization)}}
        response=context.generate(root,settings.gemini_analysis_model,payload,audio_seconds=seconds)
        candidate=response.get('candidates',[{}])[0]
        if candidate.get('finishReason')!='STOP':
            raise ValueError('Incomplete speaker response')
        text=''.join(p.get('text','') for p in candidate.get('content',{}).get('parts',[]) if not p.get('thought'))
        integrate(Diarization.model_validate_json(text),registry,turns,start,end-start)
    turns.sort(key=lambda t:(t['start'],t['end']))
    overlaps=[]
    for i,turn in enumerate(turns):
        for other in turns[i+1:]:
            if other['start']>=turn['end']:
                break
            if turn['speakerId'] and other['speakerId'] and turn['speakerId']!=other['speakerId']:
                overlaps.append(dict(start=other['start'],end=min(turn['end'],other['end']),
                    speakerIds=[turn['speakerId'],other['speakerId']]))
    for seg in transcript['segments']:
        matching=[t for t in turns if t['start']<seg['end'] and t['end']>seg['start']]
        seg['speakerIds']=sorted({t['speakerId'] for t in matching if t['speakerId']})
        seg['speakerUncertain']=not matching or any(t['uncertain'] or not t['speakerId'] for t in matching)
    output=dict(speakers=list(registry.values()),turns=turns,overlaps=overlaps,segments=transcript['segments'],
                manualReviewRequired=True,method='gemini_reference_audio')
    temp=target/'speakers.tmp'
    temp.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(target/'speakers.json')
    return dict(file='transcripts/speakers.json',speakerCount=len(registry),overlapCount=len(overlaps),
                speakers=list(registry.values()),manualReviewRequired=True)
