"""Stable job-local casting using documented Gemini prebuilt voices."""
from datetime import datetime, UTC

from app.core.config import settings
from app.services.gemini_client import GeminiClient
from app.services.tts import build_tts_payload, decode_tts_audio

VOICE_PROFILES = {
    'Zephyr': ('female', 'young', 'bright'),
    'Puck': ('male', 'young', 'upbeat'),
    'Charon': ('male', 'adult', 'informative'),
    'Kore': ('female', 'adult', 'firm'),
    'Fenrir': ('male', 'adult', 'excitable'),
    'Leda': ('female', 'young', 'youthful'),
    'Orus': ('male', 'adult', 'firm'),
    'Aoede': ('female', 'young', 'breezy'),
    'Callirrhoe': ('female', 'adult', 'easy-going'),
    'Autonoe': ('female', 'adult', 'bright'),
    'Enceladus': ('male', 'adult', 'breathy'),
    'Iapetus': ('male', 'adult', 'clear'),
    'Umbriel': ('male', 'adult', 'easy-going'),
    'Algieba': ('male', 'adult', 'smooth'),
    'Despina': ('female', 'adult', 'smooth'),
    'Erinome': ('female', 'adult', 'clear'),
    'Algenib': ('male', 'senior', 'gravelly'),
    'Rasalgethi': ('male', 'senior', 'informative'),
    'Laomedeia': ('female', 'young', 'upbeat'),
    'Achernar': ('female', 'young', 'soft'),
    'Alnilam': ('male', 'adult', 'firm'),
    'Schedar': ('male', 'adult', 'even'),
    'Gacrux': ('female', 'senior', 'mature'),
    'Pulcherrima': ('female', 'adult', 'forward'),
    'Achird': ('male', 'young', 'friendly'),
    'Zubenelgenubi': ('male', 'young', 'casual'),
    'Vindemiatrix': ('female', 'senior', 'gentle'),
    'Sadachbia': ('male', 'young', 'lively'),
    'Sadaltager': ('male', 'adult', 'knowledgeable'),
    'Sulafat': ('female', 'adult', 'warm'),
}
VOICE_STYLES = {name: style for name, (_, _, style) in VOICE_PROFILES.items()}
SAMPLE_TEXT = 'Bugun go‘zal kun. O‘zbekiston bo‘ylab sayohat qilamiz. G‘ayrat, shijoat va mehr bilan olg‘a boramiz.'


def _pick_voice(available: list[str], gender: str, age_group: str, description: str) -> tuple[str, str]:
    target_age = 'young' if age_group == 'child' else age_group
    pool = [v for v in available if VOICE_PROFILES[v][0] == gender] if gender in ('female', 'male') else available
    if not pool:
        pool = available
    if target_age in ('young', 'adult', 'senior'):
        age_pool = [v for v in pool if VOICE_PROFILES[v][1] == target_age]
        if age_pool:
            pool = age_pool
    preferred = next((v for v in pool if VOICE_PROFILES[v][2] in description), pool[0])
    matched_gender = gender in ('female', 'male') and VOICE_PROFILES[preferred][0] == gender
    matched_style = VOICE_PROFILES[preferred][2] in description
    if matched_gender and target_age in ('young', 'adult', 'senior'):
        rationale = f'Gender ({gender}) and age ({age_group}) match'
    elif matched_style:
        rationale = 'Descriptive style match'
    else:
        rationale = 'Distinct available voice; review required'
    return preferred, rationale


def _pick_navoiy_voice(
    navoiy_all: dict[str, dict],
    used: set[str],
    gender: str,
    age_group: str,
    allowed_ids: set[str] | None = None,
) -> str:
    """Pick the best distinct enabled Navoiy voice matching gender and ageGroup."""
    if allowed_ids:
        pool = [(vid, info) for vid, info in navoiy_all.items() if vid in allowed_ids]
    else:
        pool = [
            (vid, info)
            for vid, info in navoiy_all.items()
            if vid != 'navoiy_clone' and info.get('enabled', True)
        ]
    if not pool:
        return 'navoiy_clone'

    # Filter by gender when known; never cross-assign male <-> female if avoidable.
    if gender in ('male', 'female'):
        gender_pool = [(vid, info) for vid, info in pool if info.get('gender') == gender]
        if not gender_pool:
            if age_group == 'child':
                child_pool = [(vid, info) for vid, info in pool if info.get('ageGroup') == 'child']
                if child_pool:
                    gender_pool = child_pool
            if not gender_pool:
                return 'navoiy_clone'
    else:
        gender_pool = pool

    if age_group != 'child':
        # A new adult character should not acquire a child's pitch just because
        # the other voices in the selected pool have already been used.
        adults = [(vid, info) for vid, info in gender_pool if info.get('ageGroup') != 'child']
        if adults:
            gender_pool = adults

    age_order = {
        'child': ('child', 'young', 'adult', 'senior', 'unknown'),
        'young': ('young', 'adult', 'child', 'senior', 'unknown'),
        'adult': ('adult', 'young', 'senior', 'unknown', 'child'),
        'senior': ('senior', 'adult', 'young', 'unknown', 'child'),
    }.get(age_group, ('young', 'adult', 'senior', 'child', 'unknown'))

    # Prefer unused voices first, then allow reuse within same gender if more characters than voices.
    for unused_only in (True, False):
        candidates = [(vid, info) for vid, info in gender_pool if not unused_only or vid not in used]
        if not candidates:
            continue
        for target_age in age_order:
            for vid, info in candidates:
                if info.get('ageGroup') == target_age:
                    return vid
        return candidates[0][0]
    return 'navoiy_clone'


def cast(speakers, existing, model, provider='gemini', defaults=None):
    result=dict(existing or {})
    used={v['voice'] for v in result.values()}
    navoiy_all = None
    if provider == 'navoiy':
        from app.services.navoiy_tts import all_navoiy_voices

        navoiy_all = all_navoiy_voices()
    defaults = defaults or {}
    for speaker in speakers:
        identity=speaker['id']
        previous = result.get(identity)
        if previous:
            voice = previous['voice']
            actual = ((navoiy_all.get(voice) or {}).get('gender') if provider == 'navoiy'
                      else VOICE_PROFILES.get(voice, (None,))[0])
            if (previous.get('source') != 'suggested' or speaker.get('gender') not in ('male', 'female')
                    or actual == speaker['gender'] or voice == 'navoiy_clone'):
                continue
        description=speaker.get('description','').lower()
        gender=speaker.get('gender','unknown')
        age_group=speaker.get('ageGroup','unknown')
        if provider == 'navoiy':
            chosen = (defaults.get('child') if age_group == 'child' else None) or defaults.get(gender)
            if isinstance(chosen, list):
                valid_list = {v for v in chosen if isinstance(v, str) and v in navoiy_all}
                default_voice = _pick_navoiy_voice(
                    navoiy_all, used, gender, age_group, allowed_ids=valid_list or None
                )
            elif isinstance(chosen, str) and chosen and chosen != 'auto' and chosen in navoiy_all:
                profile = navoiy_all[chosen]
                if gender in ('male', 'female') and chosen != 'navoiy_clone' and profile.get('gender') != gender:
                    default_voice = _pick_navoiy_voice(navoiy_all, used, gender, age_group)
                else:
                    default_voice = chosen
            else:
                default_voice = _pick_navoiy_voice(navoiy_all, used, gender, age_group)
            used.add(default_voice)
            profile = navoiy_all.get(default_voice) or {}
            pitch = float(profile.get('pitchShiftSemitones', 2.5 if age_group == 'child' else 0.0))
            if age_group == 'child' and pitch == 0.0:
                pitch = 2.5
            result[identity]=dict(voice=default_voice,model=model or 'navoiy-tts',source='suggested',
                gender=gender,ageGroup=age_group,
                pitchShiftSemitones=pitch,
                rationale='Navoiy TTS active voice pool + gender/age match',
                originalDescription=speaker.get('description',''),pronunciationReviewed=True,
                updatedAt=datetime.now(UTC).isoformat())
            continue
        available=[voice for voice in VOICE_STYLES if voice not in used]
        if gender in ('male', 'female') and not any(VOICE_PROFILES[v][0] == gender for v in available):
            available = [v for v in VOICE_STYLES if VOICE_PROFILES[v][0] == gender]
        if not available:
            raise ValueError('Distinct prebuilt voices exhausted; manual casting required')
        preferred,rationale=_pick_voice(available,gender,age_group,description)
        result[identity]=dict(voice=preferred,model=model,source='suggested',
            gender=gender,ageGroup=age_group,
            pitchShiftSemitones=2.5 if age_group=='child' else 0.0,
            rationale=rationale,
            originalDescription=speaker.get('description',''),pronunciationReviewed=False,
            updatedAt=datetime.now(UTC).isoformat())
        used.add(preferred)
    return result


def assign(path,context):
    speakers=context.results['detecting_speakers']['output']['speakers']
    provider=context.doc.get('ttsProvider') or settings.tts_provider
    if provider == 'elevenlabs':
        from app.services.elevenlabs_tts import cast as eleven_cast
        mapping = eleven_cast(speakers, context.doc.get('voiceAssignments'), context.doc.get('elevenlabsVoices'))
        context.save(voiceAssignments=mapping)
        return dict(speakerCount=len(mapping), manualReviewRequired=True, provider=provider)
    model='navoiy-tts' if provider=='navoiy' else settings.gemini_tts_model
    mapping=cast(speakers,context.doc.get('voiceAssignments'),model,provider=provider,defaults=context.doc.get('navoiyVoices'))
    context.save(voiceAssignments=mapping)
    return dict(speakerCount=len(mapping),manualReviewRequired=provider!='navoiy',provider=provider)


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
        payload, _ = build_tts_payload({'start': 0.0, 'end': 8.0, 'text': SAMPLE_TEXT}, None, voice, model)
        response=client.generate(model,payload)
        raw, _ = decode_tts_audio(response)
        temporary=destination.with_suffix('.tmp')
        temporary.write_bytes(raw)
        temporary.replace(destination)
        return destination,client.summary()
    finally:
        client.close()
