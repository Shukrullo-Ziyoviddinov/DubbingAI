import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.core.config import settings
from app.services import navoiy_tts, take_selection
from app.services.pronunciation import compare_text, pronunciation_text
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

