from datetime import datetime, UTC
from uuid import UUID
from fastapi import APIRouter,Depends,HTTPException,Request
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from app.api.jobs import existing
from app.core.database import collection
from app.services.cleanup_service import SCOPE
from app.services.voice_manager import VOICE_STYLES,sample
from app.services.gemini_client import AIError

router=APIRouter(prefix='/api')


class VoiceChange(BaseModel):
    voice: str
    revision: int = Field(ge=0)


@router.get('/voices')
def catalog():
    return dict(voices=[dict(name=name,style=style) for name,style in VOICE_STYLES.items()],
                source='https://ai.google.dev/gemini-api/docs/speech-generation',verifiedAt='2026-12-22')


@router.patch('/jobs/{job_id}/voices/{speaker_id}')
def change(speaker_id:str,body:VoiceChange,doc=Depends(existing),jobs=Depends(collection)):
    if body.voice not in VOICE_STYLES:
        raise HTTPException(422,'Ovoz topilmadi')
    mapping=dict(doc.get('voiceAssignments',{}))
    if speaker_id not in mapping:
        raise HTTPException(404,'Gapiruvchi topilmadi')
    if doc['status'] not in ('ready','failed','cancelled'):
        raise HTTPException(409,'Avval faol jarayonni to‘xtating')
    if any(key!=speaker_id and value['voice']==body.voice for key,value in mapping.items()):
        raise HTTPException(409,'Bu ovoz boshqa personajga biriktirilgan')
    mapping[speaker_id]={**mapping[speaker_id], 'voice':body.voice,'source':'manual',
                        'pronunciationReviewed':False,'updatedAt':datetime.now(UTC).isoformat()}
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
