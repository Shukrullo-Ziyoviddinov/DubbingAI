import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.core.config import settings
from app.services import navoiy_tts, take_selection
from app.services.pronunciation import alternate_case, compare_text, pronunciation_text
from app.services.speech_verification import UzbekVerifier, align_letters, verifier_identity
from app.services.take_selection import speech_summary, worse_replacement


def test_lexicon_matches_whole_words_once_and_preserves_markup(tmp_path, monkeypatch):
    path = tmp_path / 'lex.json'
    monkeypatch.setattr(settings, 'navoiy_lexicon', path)
    path.write_text(json.dumps({"New": "Nyu", "New York": "Nyu York", "Nyu": "Boshqa",
                                "breath": "nafas", "o'g'il": "o'g'ul"}), encoding='utf8')
    assert pronunciation_text("NEW YORK [breath] News O‘g‘il o‘g‘lim") == "Nyu York [breath] News o'g'ul o'g'lim"
    for invalid in ['', '[breath]', 'a<|endofprompt|>', '...']:
        path.write_text(json.dumps({'Ali': invalid}))
        with pytest.raises(ValueError, match='Invalid pronunciation'):
            pronunciation_text('Ali')


def test_differences_account_for_apostrophes_and_uzbek_digraphs():
    assert compare_text("[breath] O‘g‘lim, shoshmang!", "o'g'lim shosh mang")['unitErrors'] == 0
    assert compare_text('Men sizga aytdim!', 'mensizga aytdim')['missingWords'] == []
    assert compare_text('Bosh', 'Bo')['omittedUnits'] == [dict(word='bosh', unit='sh', atEnd=True)]
    assert compare_text('Yo‘q.', 'yoq')['unitErrors'] == 1
    r = compare_text('Ayollar uni yoqtirmaydi.', 'Ayollar uni yoqtirm')
    assert ''.join(x['unit'] for x in r['omittedUnits']) == 'aydi'
    assert compare_text('Ayollar uni yoqtirmaydi.', 'Ayollar yoqtirmaydi')['missingWords'] == ['uni']
    assert compare_text('Siz keldingiz', 'siz siz keldingiz')['extraWords'] == ['siz']


def test_ctc_blank_between_repeats_and_cut_tail():
    symbols = ['|', 'a', 'b', '[PAD]']
    verifier = UzbekVerifier(SimpleNamespace(config=SimpleNamespace(pad_token_id=3)),
                             {s: i for i, s in enumerate(symbols)})
    ids = [3, 1, 1, 3, 1, 3, 2, 3, 3]
    logp = np.full((len(ids), 4), -20, dtype=np.float32)
    logp[np.arange(len(ids)), ids] = 0
    assert verifier.compare(logp, 'Aab')['recognized'] == 'aab'
    assert verifier.compare(logp, 'Aab')['alignment'] == 1
    assert verifier.compare(logp, 'Aaba')['weakLetters'][-1]['position'] == 4
    assert align_letters(logp[:2], [1, 1], 3) is None
    assert align_letters(logp[:1], [], 3) is None


@pytest.mark.parametrize('script, decoded, word, unit, heard, index', [
    ('Qachon keladi?', 'kachon keladi', 'qachon', 'q', 'k', 1),
    ("Bu qonuniy ish.", 'bu konuniy ish', 'qonuniy', 'q', 'k', 1),
    ("Bugun vaqtim yo‘q.", "bugun vaktim yo'q", 'vaqtim', 'q', 'k', 3),
    ('G‘alati.', 'galati', "g'alati", "g'", 'g', 1),
    ('U tog‘ga chiqdi.', 'u togga chiqdi', "tog'ga", "g'", 'g', 3),
    ("Qishlog‘imga.", "qishlogimga", "qishlog'imga", "g'", 'g', 6),
    ('Janob Hotorn.', 'janob hoton', 'hotorn', 'r', '', 5),
    ('Ertaga boramiz.', 'etaga boramiz', 'ertaga', 'r', '', 2),
    ('Bu kitob yaxshi.', 'bu kitob yashi', 'yaxshi', 'x', '', 3),
    ('Qishloq.', 'qisloq', 'qishloq', 'sh', 's', 3),
    ('Qo‘ng‘iroq.', 'qo‘ngiroq', "qo'ng'iroq", "g'", 'g', 4),
    ('Yong‘oq.', 'yongoq', "yong'oq", "g'", 'g', 4),
])
def test_local_letter_position_even_when_average_error_is_low(script, decoded, word, unit, heard, index):
    issues = compare_text(script, decoded)['letterIssues']
    assert [(e['word'], e['unit'], e['heard'], e['position']) for e in issues] == [
        (word, unit, heard, index)]


def test_uzbek_apostrophe_is_part_of_alignment_evidence():
    symbols = ['|', 'g', 'a', '‘', '[PAD]']
    verifier = UzbekVerifier(SimpleNamespace(config=SimpleNamespace(pad_token_id=4)),
                             {s: i for i, s in enumerate(symbols)})
    def run(ids):
        logp = np.full((len(ids), len(symbols)), -24, dtype=np.float32)
        logp[np.arange(len(ids)), ids] = 0
        return verifier.compare(logp, 'G‘a')
    missing = run([4, 1, 4, 2, 4])
    assert missing['weakLetters'][0]['letter'] == "g'" and missing['alignment'] < .6
    good = run([4, 1, 3, 2, 4])
    assert good['weakLetters'] == [] and good['alignment'] == 1


def test_older_saved_reading_gets_letter_review_without_changing_cache():
    old = dict(compare_text("G'alati.", 'galati'), weakLetters=[])
    del old['letterIssues']
    item = dict(verification=dict(mode='local', needsReview=False, spans=[
        dict(selectedSeed=14, candidates=[dict(seed=14, speech=old)])]))
    summary = speech_summary(item)
    assert summary['needsReview'] and summary['letterIssues'][0]['unit'] == "g'"
    assert 'letterIssues' not in old and not item['verification']['needsReview']


def test_case_retry_is_limited_to_the_failed_occurrence_and_keeps_tags():
    script = "[breath] Hotorn, janob Hotorn!"
    report = compare_text(script, "hotorn janob hoton")
    assert alternate_case(script, report) == "[breath] Hotorn, janob hotorn!"
    assert alternate_case(script, compare_text(script, script)) == script
    middle = "Qishlog'imga vaqtida boraman."
    wrong = compare_text(middle, 'qishlogimga vaktida boraman')
    assert alternate_case(middle, wrong) == "QishloG'imga vaQtida boraman."


@pytest.mark.parametrize('text, wrong, retry, plain', [
    ('Janob Hotorn, keling.', 'janob hoton keling', 'Janob hotorn, keling.', False),
    ('Bu qonuniy ish.', 'bu konuniy ish', 'Bu qonuniy ish.', True),
])
def test_targeted_retry_keeps_the_reference_and_checks_the_unmodified_script(
        tmp_path, monkeypatch, text, wrong, retry, plain):
    ref = tmp_path / 'ref.wav'
    sf.write(ref, np.ones(24000)*.1, 16000)
    calls = []

    def speak(model, form, instruction, prompt, speed):
        calls.append((form, prompt, instruction))
        return np.pad(np.full(20500, .05, np.float32), 2400)

    def check(audio, script):
        assert script == text
        heard = wrong if len(calls) < 4 else text
        return dict(compare_text(script, heard), alignment=.95, aligned=True, weakLetters=[])

    monkeypatch.setattr(navoiy_tts, 'load_navoiy_tts', lambda: object())
    monkeypatch.setattr(navoiy_tts, '_extract_speaker_embedding', lambda _: None)
    monkeypatch.setattr(navoiy_tts, 'verifier_identity', lambda: ('local',))
    monkeypatch.setattr(navoiy_tts, 'get_verifier', lambda _: SimpleNamespace(check=check))
    monkeypatch.setattr(navoiy_tts, '_synthesize_single_span', speak)
    monkeypatch.setattr(navoiy_tts, '_resample_audio', lambda a, *args: a)
    monkeypatch.setattr(take_selection, 'delivery_features', lambda a: {})
    monkeypatch.setattr(settings, 'navoiy_max_takes', 5)
    _, meta = navoiy_tts.synthesize_navoiy_segment(text, ref)
    assert len(calls) == 4 and calls[-1][0] == retry
    assert all(prompt is calls[0][1] for _, prompt, _ in calls)
    assert (calls[-1][2] == '<|endofprompt|>') == plain
    span = meta['verification']['spans'][0]
    assert span['selectedIndex'] == 3
    assert (span['selectedSeed'] == span['candidates'][0]['seed']) == plain
    assert meta['spokenText'] == meta['scriptText'] == text
    assert not speech_summary(meta)['letterIssues'] and not speech_summary(meta)['needsReview']


def test_substitution_cannot_win_just_by_fitting_the_slot(monkeypatch):
    expected = "Shu ishni ertaga qilish uchun vaqtim yetarli bo'ladi."
    monkeypatch.setattr(take_selection, 'delivery_features', lambda _: {})
    def assess(text, length):
        verifier = SimpleNamespace(check=lambda *_: dict(compare_text(expected, text),
                                   aligned=True, alignment=1, weakLetters=[]))
        return take_selection.assess_take(np.zeros(length), verifier, expected, None, 1., {}, [])
    short = assess(expected.replace('vaqtim', 'vaktim'), 16000)
    complete = assess(expected, 29000)
    assert short['needsReview'] and not complete['needsReview']
    assert take_selection.take_rank(complete) > take_selection.take_rank(short)


def test_required_verifier_never_silently_bypassed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'navoiy_verifier_dir', tmp_path)
    monkeypatch.setattr(settings, 'navoiy_verification', 'required')
    with pytest.raises(RuntimeError, match='install_uzbek_verifier'):
        verifier_identity()
    monkeypatch.setattr(settings, 'navoiy_verification', 'auto')
    assert verifier_identity() == ('unavailable',)
    monkeypatch.setattr(settings, 'navoiy_verification', 'off')
    assert verifier_identity() == ('off',)


def test_recovery_only_breaks_between_complete_sentences():
    text = "[breath] Meni deb buvijonimga qarshi chiqdingizku! Siz hammadan zo'rsiz, dedingiz..."
    halves = navoiy_tts._recovery_sentences(text)
    assert len(halves) == 2 and halves[0].endswith('!') and ' '.join(halves) == text
    for unbroken in [text.replace('!', '...'), text.replace('!', ','), 'Rost. Ha!', text.replace('!', '')]:
        assert navoiy_tts._recovery_sentences(unbroken) == [unbroken]


def test_sync_rechecks_cut_endings_but_ignores_word_spacing(tmp_path, monkeypatch):
    from app.services import speech_verification
    src = tmp_path / 'line.wav'
    sf.write(src, np.ones(24000) * .1, 24000)
    speech = 'Ayollar uni yoqtirmaydi.'
    data = dict(spokenText=speech, verification=dict(spans=[
        dict(selectedSeed=1, candidates=[dict(seed=1, speech=dict(unitErrors=0))])]))
    for heard, flag in [('ayollar uni yoqtirmay', True), ('ayollaruni yoqtirmaydi', False)]:
        def recognize(samples, expected):
            assert samples.shape == (16000,)
            return dict(compare_text(expected, heard), aligned=True, weakLetters=[])
        monkeypatch.setattr(speech_verification, 'get_verifier', lambda _: SimpleNamespace(check=recognize))
        monkeypatch.setattr(speech_verification, 'verifier_identity', lambda: ('local',))
        assert speech_verification.check_sync_audio(src, data)['needsReview'] is flag


def test_sync_checks_consonant_even_if_total_errors_did_not_increase(tmp_path, monkeypatch):
    from app.services import speech_verification
    src = tmp_path / 'line.wav'
    sf.write(src, np.ones(16000)*.1, 16000)
    item = dict(spokenText='Qarang, vaqt bor.', verification=dict(spans=[
        dict(selectedSeed=1, candidates=[dict(seed=1, speech=dict(unitErrors=1))])]))
    fake = SimpleNamespace(check=lambda _, expected: dict(compare_text(expected, 'qarang vakt bor'),
                                                         aligned=True, weakLetters=[]))
    monkeypatch.setattr(speech_verification, 'get_verifier', lambda _: fake)
    monkeypatch.setattr(speech_verification, 'verifier_identity', lambda: ('local',))
    result = speech_verification.check_sync_audio(src, item)
    assert result['needsReview'] and result['letterIssues'][0]['word'] == 'vaqt'


@pytest.mark.parametrize('heard,selected,review', [
    (['Ayollar uni', 'Ayollar uni yoqtirmaydi'], 2, False),
    (['Ayollar uni yoqtirmaydi', 'Ayollar uni'], 1, False),
    (['Ayollar uni', 'Ayollar uni yoqtirm', 'Ayollar uni yoqtirmaydi'], 3, False),
    (['Ayollar uni', 'Ayollar uni yoqtirm', ''], 2, True),
])
def test_multi_take_selection_keeps_full_words(tmp_path, monkeypatch, heard, selected, review):
    ref = tmp_path / 'speaker.wav'
    sf.write(ref, np.ones(24000) * .1, 16000)
    calls = []

    def make_audio(model, text, instruction, prompt, speed):
        calls.append((text, instruction))
        return np.pad(np.full(36000, len(calls) * .1, dtype=np.float32), 2400)

    def recognize(audio, expected):
        return dict(compare_text(expected, heard[len(calls) - 1]), alignment=.9, aligned=True, weakLetters=[])

    monkeypatch.setattr(navoiy_tts, 'load_navoiy_tts', lambda: object())
    monkeypatch.setattr(navoiy_tts, '_extract_speaker_embedding', lambda _: None)
    monkeypatch.setattr(navoiy_tts, 'verifier_identity', lambda: ('local',))
    monkeypatch.setattr(navoiy_tts, 'get_verifier', lambda _: SimpleNamespace(check=recognize))
    monkeypatch.setattr(navoiy_tts, '_synthesize_single_span', make_audio)
    monkeypatch.setattr(navoiy_tts, '_resample_audio', lambda a, *args: a)
    monkeypatch.setattr(take_selection, 'delivery_features', lambda a: {})
    monkeypatch.setattr(settings, 'navoiy_max_takes', 3)
    text = 'Ayollar uni yoqtirmaydi.'
    wav, meta = navoiy_tts.synthesize_navoiy_segment(text, ref, seed=50)
    assert len(calls) == len(heard) and len(set(calls)) == 1
    assert meta['verification']['spans'][0]['selectedSeed'] == 49 + selected
    assert sf.read(io.BytesIO(wav))[0].max() == pytest.approx(.1 * selected, abs=.0001)
    summary = speech_summary(meta)
    assert summary['needsReview'] == review
    assert summary['recognized'] == heard[selected - 1].lower()
    assert summary['takes'] == len(heard)
    assert worse_replacement(meta, {}) and not worse_replacement(meta, meta)



def test_vowel_change_requires_weak_alignment_at_same_character():
    expected = "Quyosh chiqdi. Bog‘da qushlar sayrayapti."
    heard = "quyosh chiqdibog'di qushlar sayrayapti"
    assert not compare_text(expected, heard)['letterIssues']
    assert not compare_text(expected, heard, weak_letters=[dict(wordIndex=2, position=5)])['letterIssues']
    result = compare_text(expected, heard, weak_letters=[dict(wordIndex=2, position=6)])
    assert result['letterIssues'] == [dict(word="bog'da", wordIndex=2, position=5, unit='a', heard='i')]
