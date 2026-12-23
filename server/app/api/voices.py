from datetime import datetime, UTC
from pathlib import Path
from uuid import UUID
from fastapi import APIRouter,Depends,File,Form,HTTPException,Request,UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from app.api.access import _require_admin
from app.api.jobs import existing
from app.core.database import collection
from app.services.cleanup_service import SCOPE
from app.services.navoiy_tts import (
    NAVOIY_VOICE_PROFILES,
    all_navoiy_voices,
    delete_custom_navoiy_voice,
    get_enabled_navoiy_voices,
    list_custom_navoiy_voices,
    navoiy_voice_audio_path,
    save_custom_navoiy_voice,
    set_enabled_navoiy_voices,
)
from app.services.voice_manager import VOICE_STYLES,sample
from app.services.gemini_client import AIError

router=APIRouter(prefix='/api')


class VoiceChange(BaseModel):
    voice: str
    revision: int = Field(ge=0)
    gender: str | None = None


class EnabledVoicesBody(BaseModel):
    voiceIds: list[str] = Field(default_factory=list)


@router.get('/voices')
def catalog(provider: str = 'gemini'):
    if provider == 'navoiy':
        voices_map = all_navoiy_voices()
        return dict(
            provider='navoiy',
            voices=[
                dict(
                    name=name,
                    style=info['label'],
                    gender=info['gender'],
                    ageGroup=info['ageGroup'],
                    enabled=bool(info.get('enabled', True)),
                    isCustom=bool(info.get('isCustom')),
                    durationSeconds=info.get('durationSeconds'),
                    audioUrl=f'/api/voices/navoiy/{name}/audio' if info.get('hasAudio') else None,
                )
                for name, info in voices_map.items()
            ],
        )
    return dict(provider='gemini', voices=[dict(name=name,style=style) for name,style in VOICE_STYLES.items()],
                source='https://ai.google.dev/gemini-api/docs/speech-generation',verifiedAt='2026-12-22')


@router.get('/voices/navoiy/{voice_id}/audio')
def get_custom_navoiy_audio(voice_id: str):
    path = navoiy_voice_audio_path(voice_id)
    if not path:
        raise HTTPException(404, 'Ovoz fayli topilmadi')
    return FileResponse(path, media_type='audio/wav')


@router.get('/admin/navoiy/voices', dependencies=[Depends(_require_admin)])
def admin_list_navoiy_voices():
    items = list_custom_navoiy_voices()
    enabled_set = set(get_enabled_navoiy_voices())
    studio_voices = [
        {
            'id': vid,
            'label': info['label'],
            'gender': info['gender'],
            'ageGroup': info['ageGroup'],
            'enabled': vid in enabled_set,
            'isCustom': False,
            'audioUrl': f'/api/voices/navoiy/{vid}/audio' if info.get('demo') else None,
        }
        for vid, info in NAVOIY_VOICE_PROFILES.items()
        if vid != 'navoiy_clone'
    ]
    return dict(
        voices=[
            {
                **it,
                'enabled': it['id'] in enabled_set,
                'isCustom': True,
                'audioUrl': f'/api/voices/navoiy/{it["id"]}/audio',
            }
            for it in items
        ],
        studioVoices=studio_voices,
        enabled=sorted(enabled_set),
    )


@router.put('/admin/navoiy/voices/enabled', dependencies=[Depends(_require_admin)])
def admin_set_enabled_navoiy_voices(body: EnabledVoicesBody):
    saved = set_enabled_navoiy_voices(body.voiceIds)
    return dict(enabled=saved)


@router.post('/admin/navoiy/voices', dependencies=[Depends(_require_admin)])
async def admin_upload_navoiy_voice(
    name: str = Form(...),
    gender: str = Form('male'),
    ageGroup: str = Form('young'),
    audio: UploadFile = File(...),
):
    raw = await audio.read()
    suffix = Path(audio.filename or 'voice.wav').suffix or '.wav'
    try:
        entry = save_custom_navoiy_voice(name, gender, ageGroup, raw, suffix=suffix)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f'Audioni qayta ishlashda xatolik: {exc}')
    return {**entry, 'audioUrl': f'/api/voices/navoiy/{entry["id"]}/audio'}


@router.delete('/admin/navoiy/voices/{voice_id}', dependencies=[Depends(_require_admin)])
def admin_delete_navoiy_voice(voice_id: str):
    if not delete_custom_navoiy_voice(voice_id):
        raise HTTPException(404, 'Ovoz topilmadi')
    return dict(deleted=True, id=voice_id)


@router.patch('/jobs/{job_id}/voices/{speaker_id}')
def change(speaker_id:str,body:VoiceChange,doc=Depends(existing),jobs=Depends(collection)):
    provider = doc.get('ttsProvider') or 'gemini'
    navoiy_map = all_navoiy_voices() if provider == 'navoiy' else {}
    if provider == 'navoiy':
        if body.voice not in navoiy_map:
            raise HTTPException(422,'Navoiy ovozi topilmadi')
    elif body.voice not in VOICE_STYLES:
        raise HTTPException(422,'Ovoz topilmadi')
    mapping=dict(doc.get('voiceAssignments',{}))
    if speaker_id not in mapping:
        raise HTTPException(404,'Gapiruvchi topilmadi')
    if doc['status'] not in ('ready','failed','cancelled','completed'):
        raise HTTPException(409,'Avval faol jarayonni to‘xtating')
    if provider != 'navoiy' and any(key!=speaker_id and value['voice']==body.voice for key,value in mapping.items()):
        raise HTTPException(409,'Bu ovoz boshqa personajga biriktirilgan')
    updated_entry = {
        **mapping[speaker_id],
        'voice': body.voice,
        'source': 'manual',
        'pronunciationReviewed': provider == 'navoiy',
        'updatedAt': datetime.now(UTC).isoformat(),
    }
    if provider == 'navoiy':
        profile = navoiy_map[body.voice]
        if profile['gender'] != 'unknown':
            updated_entry['gender'] = profile['gender']
        if profile['ageGroup'] != 'unknown':
            updated_entry['ageGroup'] = profile['ageGroup']
        updated_entry['pitchShiftSemitones'] = profile['pitchShiftSemitones']
    if body.gender in ('female', 'male', 'unknown'):
        updated_entry['gender'] = body.gender
    mapping[speaker_id] = updated_entry
    revision=doc.get('voiceRevision',0)
    if revision!=body.revision:
        raise HTTPException(409,'Ovozlar yangilangan. Sahifani yangilang.')
    query={**SCOPE,'_id':doc['_id'],'status':doc['status']}
    query['$or']=[{'voiceRevision':revision},{'voiceRevision':{'$exists':False}}] if revision==0 else [{'voiceRevision':revision}]
    updated=jobs.update_one(query,{
        '$set':{'voiceAssignments':mapping,'voiceRevision':revision+1},
        '$unset':{'stageResults.synthesizing_tts':'','tts':'','stageResults.synchronizing_audio':'','sync':'','stageResults.mixing_audio':'','mix':'','stageResults.checking_quality':'','qc':'','stageResults.exporting_video':'','export':'','outputFileKey':''},
    })
    if not updated.matched_count:
        raise HTTPException(409,'Vazifa holati o‘zgardi')
    return dict(voiceAssignments=mapping,voiceRevision=revision+1)


@router.post('/jobs/{job_id}/voices/{speaker_id}/sample')
def create_sample(speaker_id:str,request:Request,doc=Depends(existing),jobs=Depends(collection)):
    voice=doc.get('voiceAssignments',{}).get(speaker_id)
    if not voice:
        raise HTTPException(404,'Ovoz biriktirilmagan')
    if doc['status']!='ready':
        raise HTTPException(409,'Vazifa tayyor bo‘lishi kerak')
    try:
        path,usage=sample(request.app.state.store.path(doc['jobId']),voice['model'],voice['voice'])
    except AIError as exc:
        raise HTTPException(503,str(exc))
    jobs.update_one({**SCOPE,'_id':doc['_id']},{'$set':usage})
    return dict(url=f'/api/jobs/{doc["jobId"]}/voice-samples/{voice["voice"]}')


@router.get('/jobs/{job_id}/voice-samples/{voice}')
def get_sample(voice:str,request:Request,doc=Depends(existing)):
    if voice not in VOICE_STYLES:
        raise HTTPException(404)
    path=request.app.state.store.path(doc['jobId'])/'voices'/(voice+'.wav')
    if path.resolve()!=path or not path.is_file():
        raise HTTPException(404,'Ovoz namunasi hali tayyor emas')
    return FileResponse(path,media_type='audio/wav')
