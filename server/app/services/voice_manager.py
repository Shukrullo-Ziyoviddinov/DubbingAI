"""Stable job-local casting using documented Gemini prebuilt voices."""
from datetime import datetime, UTC

from app.core.config import settings
from app.services.gemini_client import GeminiClient
from app.services.tts import decode_tts_audio

VOICE_STYLES = {
    'Zephyr':'bright','Puck':'upbeat','Charon':'informative','Kore':'firm','Fenrir':'excitable',
    'Leda':'youthful','Orus':'firm','Aoede':'breezy','Callirrhoe':'easy-going','Autonoe':'bright',
    'Enceladus':'breathy','Iapetus':'clear','Umbriel':'easy-going','Algieba':'smooth',
    'Despina':'smooth','Erinome':'clear','Algenib':'gravelly','Rasalgethi':'informative',
    'Laomedeia':'upbeat','Achernar':'soft','Alnilam':'firm','Schedar':'even','Gacrux':'mature',
    'Pulcherrima':'forward','Achird':'friendly','Zubenelgenubi':'casual','Vindemiatrix':'gentle',
    'Sadachbia':'lively','Sadaltager':'knowledgeable','Sulafat':'warm'}
SAMPLE_TEXT = 'Bugun go‘zal kun. O‘zbekiston bo‘ylab sayohat qilamiz. G‘ayrat, shijoat va mehr bilan olg‘a boramiz.'


def cast(speakers, existing, model):
    result=dict(existing or {})
    used={v['voice'] for v in result.values()}
    for speaker in speakers:
        identity=speaker['id']
        if identity in result:
            continue
        available=[voice for voice in VOICE_STYLES if voice not in used]
        if not available:
            raise ValueError('Distinct prebuilt voices exhausted; manual casting required')
        description=speaker.get('description','').lower()
        preferred=next((v for v in available if VOICE_STYLES[v] in description),available[0])
        result[identity]=dict(voice=preferred,model=model,source='suggested',
            rationale='Descriptive style match' if VOICE_STYLES[preferred] in description else 'Distinct available voice; review required',
            originalDescription=speaker.get('description',''),pronunciationReviewed=False,
            updatedAt=datetime.now(UTC).isoformat())
        used.add(preferred)
    return result


def assign(path,context):
    speakers=context.results['detecting_speakers']['output']['speakers']
    mapping=cast(speakers,context.doc.get('voiceAssignments'),settings.gemini_tts_model)
    context.save(voiceAssignments=mapping)
    return dict(speakerCount=len(mapping),manualReviewRequired=True)


def sample(workspace, model, voice):
    if voice not in VOICE_STYLES:
        raise ValueError('Unknown prebuilt voice')
    target=workspace/'voices'
    if target.resolve()!=target or target.is_junction():
        raise ValueError('Invalid voice directory')
    target.mkdir(exist_ok=True)
    destination=target/(voice+'.wav')
    client=GeminiClient(workspace)
    try:
        payload={'contents':[{'parts':[{'text':'Speak naturally in Uzbek. Read only this text: '+SAMPLE_TEXT}]}],
            'generationConfig':{'responseModalities':['AUDIO'],'speechConfig':{
                'voiceConfig':{'prebuiltVoiceConfig':{'voiceName':voice}}}}}
        response=client.generate(model,payload)
        raw, _ = decode_tts_audio(response)
        temporary=destination.with_suffix('.tmp')
        temporary.write_bytes(raw)
        temporary.replace(destination)
        return destination,client.summary()
    finally:
        client.close()
