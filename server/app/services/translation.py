"""Contextual Uzbek adaptation and independent Gemini review."""
import json
from app.core.config import settings
from app.schemas.translation import TranslationBatch, TranslationReview, validate_coverage, duration_advisory
from app.services.gemini_client import response_schema
from app.services.uzbek_dialogue import DIALOGUE_DIRECTION, annotated_dialogue, edit_dialogue, speech_deadline


def _budget(segments, index, duration):
    seg = segments[index]
    following = segments[index + 1] if index + 1 < len(segments) else None
    deadline = speech_deadline(seg['end'], following and following['start'], duration)
    seconds = max(0.2, deadline - seg['start'])
    return {**seg, 'targetSeconds': round(seconds, 2), 'suggestedSyllables': max(3, round(seconds * 5))}


def structured(context,root,model,prompt,schema):
    response=context.generate(root,model,{'contents':[{'role':'user','parts':[{'text':prompt}]}],
        'generationConfig':{'temperature':0,'responseMimeType':'application/json',
                            'responseJsonSchema':response_schema(schema)}})
    candidate=response.get('candidates',[{}])[0]
    if candidate.get('finishReason')!='STOP':
        raise ValueError('Incomplete translation response')
    text=''.join(p.get('text','') for p in candidate.get('content',{}).get('parts',[]) if not p.get('thought'))
    return schema.model_validate_json(text)


def translate(path,context):
    if context.doc.get('targetLanguage','uz')!='uz':
        raise ValueError('This stage currently supports Uzbek output')
    root=path.parent.parent
    source=json.loads((root/'transcripts/transcript.json').read_text(encoding='utf-8'))
    if (root/'transcripts/speakers.json').is_file():
        source['segments']=json.loads((root/'transcripts/speakers.json').read_text(encoding='utf-8'))['segments']
    emotions=json.loads((root/'transcripts/emotions.json').read_text(encoding='utf-8'))
    scenes=json.loads((root/'frames/manifest.json').read_text(encoding='utf-8'))
    segments=source['segments']
    if len({s['id'] for s in segments})!=len(segments):
        raise ValueError('Duplicate original segment IDs')
    output=root/'translated'
    output.mkdir(exist_ok=True)
    if output.resolve()!=output or output.is_junction():
        raise ValueError('Invalid translation directory')
    # Optional editorial glossary, preserved separately from generated output.
    terms={}
    if (output/'glossary.json').is_file():
        from app.schemas.translation import GlossaryEntry
        for item in json.loads((output/'glossary.json').read_text(encoding='utf-8')):
            entry=GlossaryEntry.model_validate(item)
            terms[entry.source.casefold()]=entry.model_dump()
    final=[]
    for start in range(0,len(segments),12):
        context.check_stop()
        context.report(int(100*start/max(1,len(segments))))
        group=segments[start:start+12]
        ids={s['id'] for s in group}
        details=[p for p in emotions['performances'] if p['segmentId'] in ids]
        scene_context=[s for s in scenes.get('scenes',[]) if s['start']<group[-1]['end'] and s['end']>group[0]['start']]
        budgeted = [_budget(segments, start + i, source.get('durationSeconds')) for i in range(len(group))]
        speakers_path=root/'transcripts/speakers.json'
        speaker_profiles=[]
        if speakers_path.is_file():
            try:
                sp_list=json.loads(speakers_path.read_text(encoding='utf-8')).get('speakers',[])
                speaker_profiles=[dict(id=sp['id'],gender=sp.get('gender','unknown'),ageGroup=sp.get('ageGroup','unknown')) for sp in sp_list if 'id' in sp]
            except Exception:
                speaker_profiles=[]
        data=dict(dialogue=budgeted,speakers=speaker_profiles,previous=segments[max(0,start-3):start],
            following=segments[start+12:start+15],previousTranslation=final[-3:],
            performance=details,sceneBoundaries=scene_context,glossary=list(terms.values()))
        prompt = DIALOGUE_DIRECTION + """
Adapt only the dialogue array for Uzbek film dubbing. Use previous and following lines for
context and previousTranslation for continuity. Identify the addressee for each turn and
distinguish inner monologue from replies. Preserve idioms by meaning and avoid literal calques.
Use consistent phonetic Uzbek spellings for names, respect the binding glossary and add new
recurring terms. Do not infer unseen events from cut times. Return each dialogue ID once.
Write the spoken line in text without acting directions. In annotatedText copy exactly those
words and punctuation. You may wrap a whole line in a matching pair such as [jahldor]...[/jahldor].
Allowed tones are xotirjam, xursand, g'amgin, jahldor, qo'rqqan, hayratda, pichirlab, mehribon,
charchagan and kinoyali. Change tone only at sentence boundaries. Mark [breath] or [laughter]
only where actually heard. Keep short answers short. Aim for suggestedSyllables, flag unresolved
timing or meaning issues with needsReview, and never claim timing has been measured.
DATA
""" + json.dumps(data, ensure_ascii=False)
        draft=structured(context,root,settings.gemini_translation_model,prompt,TranslationBatch)
        validate_coverage(draft.lines,group)
        for entry in draft.glossary:
            key=entry.source.casefold()
            if key in terms and terms[key]['target']!=entry.target:
                raise ValueError('Conflicting glossary translation')
            terms[key]=entry.model_dump()
        if len(terms)>200:
            raise ValueError('Glossary exceeds supported context size')
        review_prompt = DIALOGUE_DIRECTION + """
Act as an independent native Uzbek dubbing editor. Read the source and surrounding turns
before the draft. Check each reply against its question. Correct awkward literal phrasing,
pronoun or role reversals, changes in respect, lost qualifiers, fused words and clipped endings.
Ensure the emotional beat, intended pauses and conversational rhythm survive reading aloud.
Keep glossary spellings. Return every dialogue ID once, with the best complete correctedText
and its exact copy in annotatedText with only valid Uzbek performance markup added.
Flag remaining issues with approved=false. The time estimate is advisory.
DATA
""" + json.dumps(dict(context=data, draft=[line.model_dump() for line in draft.lines],
                      glossary=list(terms.values())), ensure_ascii=False)
        reviewed=structured(context,root,settings.gemini_qc_model,review_prompt,TranslationReview)
        validate_coverage(reviewed.lines,group)
        by_id={line.segmentId:line for line in reviewed.lines}
        draft_by_id={line.segmentId:line for line in draft.lines}
        for original, budget in zip(group, budgeted):
            line=by_id[original['id']]
            issues=list(line.issues)
            for term in terms.values():
                if term['source'].casefold() in original['text'].casefold() and term['target'].casefold() not in line.correctedText.casefold():
                    issues.append('glossary_mismatch: '+term['source'])
            clean_text = edit_dialogue(line.correctedText, original['text'])
            if not clean_text:
                raise ValueError('Reviewed dialogue contains no spoken text')
            synced_annotated=annotated_dialogue(clean_text, line.annotatedText or draft_by_id[original['id']].annotatedText)
            timing=duration_advisory(clean_text, budget['targetSeconds'])
            final.append(dict(id=original['id'],start=original['start'],end=original['end'],
                originalText=original['text'],text=clean_text,
                annotatedText=synced_annotated,
                speakerIds=original.get('speakerIds',[]),
                addressee=draft_by_id[original['id']].addressee,
                adaptationNote=draft_by_id[original['id']].adaptationNote,issues=issues,
                needsReview=bool(issues) or not line.approved or draft_by_id[original['id']].needsReview or timing['timingRisk'],
                **timing))
    result=dict(sourceLanguage=source['language'],targetLanguage='uz',segments=final,glossary=list(terms.values()),
        provider='gemini',translationModel=settings.gemini_translation_model,reviewModel=settings.gemini_qc_model,
        manualReviewRequired=True,audioTimingVerified=False)
    temporary=output/'dialogue_uz.tmp'
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(output/'dialogue_uz.json')
    return dict(file='translated/dialogue_uz.json',segmentCount=len(final),targetLanguage='uz',
                reviewCount=sum(s['needsReview'] for s in final),audioTimingVerified=False)
