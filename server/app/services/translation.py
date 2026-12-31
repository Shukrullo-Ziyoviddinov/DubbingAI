"""Contextual Uzbek adaptation and independent Gemini review."""
import json
from time import perf_counter
from app.core.config import settings
from app.schemas.translation import GlossaryEntry, TranslationBatch, TranslationReview, validate_coverage, duration_advisory
from app.services.gemini_client import response_schema
from app.services.uzbek_dialogue import (
    DIALOGUE_DIRECTION, address_form, annotated_dialogue, canonical, dialogue_issues, edit_dialogue, idiom_hint,
    interrupted, speech_deadline,
)


_SCENE = """
Har bir vaziyatni o‘zbek aktyori qanday o‘ynashini tasavvur qiling. Kesatiqni izohlab
bermang, tinglovchi uni gapdan sezsin. Ikki gapni yonma-yon aytib ko‘ring. Masalan,
"Did you miss me?" — "Like a toothache." suhbatida "Sog‘indingmi?" — "Ha, tish
og‘rig‘idek!" javobi kulgini saqlaydi. Yakka so‘zli javobni ham oldingi savol
ma’nosiga qarab ayting. Kimning gapi qaysi joyda bo‘lingan bo‘lsa, o‘sha joyda to‘xtang.
Tugallanmagan gapda ham so‘nggi aytilgan so‘zni butun yozing, keyin ko‘p nuqta qo‘ying.
Transkripsiyadagi tinish belgilari xato bo‘lishi mumkin. Bir fikr ikki replikaga bo‘lingan
bo‘lsa, ikkalasini birga o‘qib shart va natija, savol va javobni farqlang.
previous va following faqat kontekst uchun. idiomHint iboraning vaziyatdagi ma’nosini
tanlashga yordam beradi. previousTranslation va addressExamples bilan
muomalani solishtiring. speakerIds, ijro va kadrlar taxminiy. Hatto bitta ovoz raqami
ostida telefonning ikki tomonidagi odamlar bo‘lishi mumkin. Dialog tartibiga qarang.
Noaniq matnda ikki ovoz aralashgan bo‘lsa, bo‘lingan fikrni o‘zingiz tugatmang, aytilgan
qismlarni tartib bilan saqlang va tekshiruvga belgilang. Bir replikadan ikkinchisiga
ma’no ko‘chirmang. Faqat dialogue ro‘yxatidagi har bir ID uchun bittadan javob yozing.
Asosiy matnda faqat aytiladigan so‘zlar bo‘lsin. annotatedText ichida shu matnni aynan
takrorlang. Ijroga asos bo‘lsagina butun gapga [jahldor]...[/jahldor] kabi juft teg
berish mumkin. Boshqa ohanglar xotirjam, xursand, g'amgin, qo'rqqan, hayratda, pichirlab,
mehribon, charchagan, kinoyali. [breath] va [laughter] faqat manbada qayd etilgan bo‘lsa.
"""
_DRAFT = DIALOGUE_DIRECTION + _SCENE + """
Siz kinodublyaj dialoglarini yozadigan o‘zbek dramaturgisiz. Har replikadagi maqsadni
anglab, gapni o‘zbekcha qayta quring. Ayniqsa savol-javobda tabiiy, lo‘nda so‘zlang.
Asl tilning so‘z tartibini takrorlash, ortiqcha -ligi, -ishini, -ayotgan kabi zanjirlardan
qoching. Mazmun sig‘sa, gapni qisqartiring. Masalan, "You said you'd come" — "Kelaman
deganding-ku!" Yangi ism va atamalarni glossary ga asl imlosi hamda bir xil o‘zbekcha
shaklda kiriting. Syujetga ta’sir qiladigan buyumning nima uchun ishlatilishini hisobga
oling, o‘xshash buyum nomi bilan almashtirmang. Berilgan lug‘atga rioya qiling. Ismlardagi ravshan imlo variantlarini
birxillashtiring, shunchaki o‘xshash ismlarni aralashtirmang. Har bir juftlik uchun
murojaatni oldindan tanlang. Notanish mijozga va xizmat ko‘rsatuvchiga odatda sizlab
gapiriladi. Egalik qo‘shimchasini ham moslang. addressee maydoniga kimga
gapirayotganini yozing (ism yoki rol, ichki nutqqa self, noma’lum bo‘lsa bo‘sh).
adaptationNote qisqa va o‘zbekcha bo‘lsin. suggestedSyllables taxminiy bo‘g‘in soni.
Mazmuni yoki vaqtga sig‘ishi shubhali joylarga needsReview belgilang.
DATA
"""
_REVIEW = DIALOGUE_DIRECTION + _SCENE + """
Siz mustaqil o‘zbek dublyaj muharririsiz. context.dialogue dagi asl suhbatni o‘qib, avval
o‘zingiz tabiiy variant tuzing. draft xom tarjima. Uning so‘zlariga bog‘lanib qolmang.
Har bir savol va javobni birga eshiting. Javob savolga mantiqan mosmi? Iboralar o‘zbek
qulog‘iga g‘alati eshitilsa, butun jumlani qayta yozing. Buyumlarning nomi va vazifasi,
qarindoshlik, egalik, kinoya, shart, qat’iylik va inkor asliday qolsin. Qat’iy gapni
gumon yoki eshitgan xabarga aylantirmang. Ketma-ket qo‘shimchalar, keraksiz rasmiy
so‘zlar va takroriy fe’llarni olib, targetSeconds ga mos, ravon variantni tanlang.
localChecks taxminiy ogohlantirishlar. check_address bo‘lsa, shu ikki odam suhbatida
olmosh, egalik qo‘shimchasi va fe’lni bir uslubga moslang. check_idiom bo‘lsa, so‘zma-so‘z
tarjimani vaziyatga mos ibora bilan almashtiring. Asl nusxa va context.glossary bilan solishtiring.
correctedText ga eng yaxshi yakuniy gapni to‘liq yozing. Tuzatgan xatolaringizni issues ga
kiritmang. Faqat hal bo‘lmagan muammolarni o‘zbekcha yozib, approved=false belgilang.
DATA
"""


def _batches(segments, scenes):
    """Prefer a pause after a complete exchange over a fixed cut in mid-conversation."""
    cuts = {round(scene['start'], 1) for scene in scenes}
    start = 0
    while len(segments) - start > 18:
        def score(i):
            left, right = segments[i - 1], segments[i]
            gap = right['start'] - left['end']
            text = left['text'].rstrip()
            split_turn = not text.endswith(('.', '!', '。', '！')) or '?' in text
            return (min(5, gap) - 2 * split_turn + 0.25 * (round(right['start'], 1) in cuts)
                    - 0.08 * abs(i - start - 14))
        end = max(range(start + 8, min(start + 18, len(segments) - 4) + 1), key=score)
        yield start, end
        start = end
    if start < len(segments):
        yield start, len(segments)


def _fields(row, *keys):
    return {key: row[key] for key in keys if key in row}


def _turn(row):
    return _fields(row, 'id', 'start', 'end', 'text', 'speakerIds', 'speakerUncertain', 'uncertain', 'language')


def _address_examples(history, group):
    speakers = {sid for row in group for sid in row.get('speakerIds', [])}
    return [example for (sid, _), example in history.items() if sid in speakers][-10:]


def _check_address(history, original, addressee, text, warnings, *, remember=True):
    """Compare a directed pair only. One character may speak differently to each listener."""
    ids = original.get('speakerIds') or []
    listener = canonical(addressee).strip()
    if (len(ids) != 1 or ids[0] == 'UNKNOWN' or original.get('speakerUncertain') or original.get('uncertain')
            or listener in ('', 'self', 'unknown', "noma'lum", canonical(ids[0]))):
        return
    form = address_form(text)
    if not form:
        return
    key = ids[0], listener
    previous = history.get(key)
    if previous and previous['form'] != form:
        warnings.append('check_address: ' + previous['form'])
    elif remember and not warnings:
        history.pop(key, None)
        history[key] = dict(speakerIds=ids, addressee=addressee, text=text, form=form)


def _budget(segments, index, duration):
    seg = segments[index]
    following = segments[index + 1] if index + 1 < len(segments) else None
    deadline = speech_deadline(seg['end'], following and following['start'], duration)
    seconds = max(0.2, deadline - seg['start'])
    return {**_turn(seg), 'targetSeconds': round(seconds, 2), 'suggestedSyllables': max(3, round(seconds * 5))}


def structured(context,root,model,prompt,schema):
    response=context.generate(root,model,{'contents':[{'role':'user','parts':[{'text':prompt}]}],
        'generationConfig':{'temperature':0.35 if schema is TranslationBatch else 0.1,'responseMimeType':'application/json',
                            'responseJsonSchema':response_schema(schema)}})
    candidate=response.get('candidates',[{}])[0]
    if candidate.get('finishReason')!='STOP':
        raise ValueError('Incomplete translation response')
    text=''.join(p.get('text','') for p in candidate.get('content',{}).get('parts',[]) if not p.get('thought'))
    return schema.model_validate_json(text)


def _final_line(original, budget, draft, review, glossary, language):
    text = edit_dialogue(review.correctedText, original['text'])
    if not text:
        raise ValueError('Reviewed dialogue contains no spoken text')
    checks = dialogue_issues(original['text'], text, glossary, language)
    issues = list(review.issues)
    annotation = review.annotatedText or draft.annotatedText
    # Do not let a rewrite silently lose a binding name or amount. Less definite
    # linguistic warnings go to review, since a paraphrase can change the grammar.
    if any(c.startswith(('glossary_mismatch:', 'check_amount', 'check_interruption')) for c in checks):
        first = edit_dialogue(draft.text, original['text'])
        if first and not dialogue_issues(original['text'], first, glossary, language):
            text, annotation = first, draft.annotatedText
            issues.extend('review_edit_rejected: ' + c for c in checks)
            checks = []
    issues.extend(checks)
    if original.get('uncertain'):
        issues.append('source_uncertain')
    if original.get('speakerUncertain'):
        issues.append('speaker_uncertain')
    if interrupted(original['text']) and text != edit_dialogue(draft.text, original['text']):
        issues.append('interruption_reworded')
    timing = duration_advisory(text, budget['targetSeconds'])
    return dict(id=original['id'], start=original['start'], end=original['end'],
                originalText=original['text'], text=text, annotatedText=annotated_dialogue(text, annotation),
                speakerIds=original.get('speakerIds', []), addressee=draft.addressee,
                adaptationNote=draft.adaptationNote, issues=list(dict.fromkeys(issues)),
                needsReview=bool(issues) or not review.approved or draft.needsReview or timing['timingRisk'],
                **timing)


def _inputs(root, items):
    source = json.loads((root / 'transcripts/transcript.json').read_text(encoding='utf-8'))
    speaker_path = root / 'transcripts/speakers.json'
    speaker_data = json.loads(speaker_path.read_text(encoding='utf-8')) if speaker_path.is_file() else {}
    segments = speaker_data.get('segments', source['segments'])
    profiles = [_fields(sp, 'id', 'gender', 'ageGroup') for sp in speaker_data.get('speakers', [])]
    performances = {p['segmentId']: _fields(p, 'segmentId', 'emotion', 'delivery', 'speed', 'intensity',
                                            'events', 'uncertain', 'evidence') for p in items}
    scenes = json.loads((root / 'frames/manifest.json').read_text(encoding='utf-8')).get('scenes', [])
    if len({s['id'] for s in segments}) != len(segments):
        raise ValueError('Duplicate original segment IDs')
    output = root / 'translated'
    output.mkdir(exist_ok=True)
    if output.resolve() != output or output.is_junction():
        raise ValueError('Invalid translation directory')
    terms = {}
    if (output / 'glossary.json').is_file():
        for item in json.loads((output / 'glossary.json').read_text(encoding='utf-8')):
            entry = GlossaryEntry.model_validate(item)
            terms[canonical(entry.source)] = entry.model_dump()
    return source, segments, profiles, performances, scenes, terms


def _draft_data(inputs, start, end, final, history):
    source, segments, profiles, performances, scenes, terms = inputs
    group = segments[start:end]
    budgeted = [_budget(segments, i, source.get('durationSeconds')) for i in range(start, end)]
    if source['language'].lower().split('-')[0] in {'en', 'english'}:
        for item in budgeted:
            if hint := idiom_hint(item['text']):
                item['idiomHint'] = hint
    data = dict(
        dialogue=budgeted, sourceLanguage=source['language'], speakers=profiles,
        previous=[_turn(s) for s in segments[max(0, start - 5):start]],
        following=[_turn(s) for s in segments[end:end + 5]],
        previousTranslation=[_fields(s, 'id', 'text', 'speakerIds', 'addressee') for s in final[-5:]],
        addressExamples=_address_examples(history, group),
        performance=[performances[s['id']] for s in group if s['id'] in performances],
        sceneBoundaries=[_fields(s, 'start', 'end') for s in scenes
                         if s['start'] < group[-1]['end'] and s['end'] > group[0]['start']],
        glossary=list(terms.values()),
    )
    return data


def start_first_draft(root, context, items):
    # Only use a spare request slot, and only after every cue for this batch is known.
    if (not hasattr(context, 'resources') or hasattr(context, 'draft_task')
            or not any(s.name == 'translating' for s in getattr(context, 'stages', ()))
            or context.doc.get('targetLanguage', 'uz') != 'uz'):
        return
    from concurrent.futures import ThreadPoolExecutor
    inputs = _inputs(root, items)
    _, segments, _, performances, scenes, _ = inputs
    start, end = next(_batches(segments, scenes))
    if not all(s['id'] in performances for s in segments[start:end]):
        return
    context.check_stop()
    prompt = _DRAFT + json.dumps(_draft_data(inputs, start, end, [], {}), ensure_ascii=False)
    model = settings.gemini_translation_model
    pool = context.resources.enter_context(ThreadPoolExecutor(max_workers=1))
    task = pool.submit(structured, context, root, model, prompt, TranslationBatch)
    context.draft_task = (model, prompt, task)


def translate(path, context, *, on_reviewed=None):
    if context.doc.get('targetLanguage', 'uz') != 'uz':
        raise ValueError('This stage currently supports Uzbek output')
    root = path.parent.parent
    emotions = json.loads((root / 'transcripts/emotions.json').read_text(encoding='utf-8'))
    inputs = _inputs(root, emotions['performances'])
    source, segments, _, _, scenes, terms = inputs
    output = root / 'translated'
    used_early_draft = False
    draft_wait = review_wait = 0.0
    final = []
    history = {}
    for start, end in _batches(segments, scenes):
        context.check_stop()
        context.report(int(100 * start / len(segments)))
        group = segments[start:end]
        data = _draft_data(inputs, start, end, final, history)
        budgeted = data['dialogue']
        prompt = _DRAFT + json.dumps(data, ensure_ascii=False)
        model = settings.gemini_translation_model
        started = perf_counter()
        early = getattr(context, 'draft_task', None)
        if early is not None:
            del context.draft_task
        if early is not None and early[:2] == (model, prompt):
            draft = early[2].result()
            used_early_draft = True
        else:
            draft = structured(context, root, model, prompt, TranslationBatch)
        draft_wait += perf_counter() - started
        validate_coverage(draft.lines, group)
        for entry in draft.glossary:
            # Earlier approved spellings and the user's glossary take priority over new suggestions.
            terms.setdefault(canonical(entry.source), entry.model_dump())
        if len(terms) > 200:
            raise ValueError('Glossary exceeds supported context size')
        data['glossary'] = list(terms.values())
        drafts = {line.segmentId: line for line in draft.lines}
        checks = {}
        draft_history = history.copy()
        for s in group:
            proposal = drafts[s['id']]
            warnings = dialogue_issues(s['text'], proposal.text, data['glossary'], source['language'])
            _check_address(draft_history, s, proposal.addressee, proposal.text, warnings)
            if s.get('uncertain'):
                warnings.append('source_uncertain')
            if s.get('speakerUncertain'):
                warnings.append('speaker_uncertain')
            if warnings:
                checks[s['id']] = warnings
        # Leave out the translator's justifications so that the editor can question the wording.
        review_data = dict(context=data, localChecks=checks, draft=[
            drafts[s['id']].model_dump(include={'segmentId', 'text', 'addressee'}) for s in group
        ])
        context.check_stop()
        started = perf_counter()
        reviewed = structured(context, root, settings.gemini_qc_model,
                              _REVIEW + json.dumps(review_data, ensure_ascii=False), TranslationReview)
        review_wait += perf_counter() - started
        validate_coverage(reviewed.lines, group)
        reviews = {line.segmentId: line for line in reviewed.lines}
        for original, budget in zip(group, budgeted):
            key = original['id']
            line = _final_line(original, budget, drafts[key], reviews[key], data['glossary'], source['language'])
            final.append(line)
            _check_address(history, original, line['addressee'], line['text'], line['issues'],
                           remember=reviews[key].approved)
            if line['issues']:
                line['needsReview'] = True
        if on_reviewed is not None and end < len(segments):
            on_reviewed(final[start:end])
    result = dict(sourceLanguage=source['language'], targetLanguage='uz', segments=final, glossary=list(terms.values()),
                  provider='gemini', translationModel=settings.gemini_translation_model, reviewModel=settings.gemini_qc_model,
                  manualReviewRequired=True, audioTimingVerified=False)
    temporary = output / 'dialogue_uz.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(output / 'dialogue_uz.json')
    return dict(file='translated/dialogue_uz.json', segmentCount=len(final), targetLanguage='uz',
                firstDraftPrefetched=used_early_draft, draftWaitSeconds=round(draft_wait, 3),
                reviewWaitSeconds=round(review_wait, 3),
                reviewCount=sum(s['needsReview'] for s in final), audioTimingVerified=False)
