import json

import pytest

from app.services import eleven_pronunciation as ep


def test_uzbek_names_cases_and_vowel_boundary():
    voice = 'Znb7CeSYbTJwksl1vVJz'
    text = 'Petra. Hotorin, Hotorinning, Petraga. Buni sira istamaydi.'
    assert ep.prepare_text(text, voice) == (
        text, 'Петра. Hótorin, Hótorinning, Петрага. Buní сира istamaydi.')
    assert ep.prepare_text(text, 'other') == (text, text)
    assert ep.prepare_text('Nosira Petranova Hotorinov sira, istamaydi. Sira bilmas.', voice)[1] == (
        'Nosira Petranova Hotorinov сира, istamaydi. Сира bilmas.')
    assert ep.prepare_text('BUNING BUNI Hotoringa.', voice)[1] == 'BUNING BUNÍ Hótoringa.'


@pytest.mark.parametrize('preserve', [True, False])
def test_export_tail(tmp_path, monkeypatch, preserve):
    from app.services import video_export
    from pathlib import Path
    def mux(cmd, **kwargs):
        assert ('-shortest' in cmd) == (not preserve)
        Path(cmd[-1]).touch()
    monkeypatch.setattr(video_export.subprocess, 'run', mux)
    video_export._mux_container(tmp_path/'in.mp4', tmp_path/'dub.wav', tmp_path/'out.mp4',
                                'mp4', False, None, 'und', preserve_tail=preserve)


def test_real_dialogue_cues_keep_target_and_tags():
    from types import SimpleNamespace
    from app.services import elevenlabs_tts as el
    req = SimpleNamespace(segment={'text': '[pause] Faqat bolalarga mukofot kerak.'},
                          performance={'targetSeconds': 2, 'emotion': [next(iter(el.TAGS))]},
                          voice='agoC45V78njTIxYzwmSb', verification=('off',), model=el.MODEL)
    prompt, config, _ = el.prepare(req)
    assert prompt == config['payload']['text']
    assert prompt.startswith('[' + next(iter(el.TAGS.values())) + '] ')
    assert prompt.endswith('Faqat bolalarga mu-kofot kerak.')
    assert req.segment['text'].endswith('mukofot kerak.')
    assert ep.prepare_text('Buruning itning', 'Znb7CeSYbTJwksl1vVJz') == (
        'Burning itning', 'Bur-ning it-ning')


@pytest.mark.parametrize('mark', list("'‘’ʼʻ`´"))
def test_spelling_only_on_whole_words(mark):
    target, _ = ep.prepare_text(f"O{mark}g{mark}zing, doringgizni! Buruning emasku san.", 'other')
    assert target == 'Og‘zing, doringizni! Burning emassan-ku.'
    text = 'Qishlog‘imga, og‘zingga, buruningiz, mukofotlar, Nosira!'
    assert ep.prepare_text(text, 'other') == (text, text)


def test_hints_per_voice(tmp_path, monkeypatch):
    path = tmp_path / 'dict.json'
    monkeypatch.setattr(ep, 'DICTIONARY', path)
    text = 'Vitaminmi? MUKOFOT.'
    assert ep.prepare_text(text, 'a') == (text, text)
    path.write_text(json.dumps({'*': {'vitaminmi':'vitamin-mi'}, 'a': {'mukofot':'mu-kofot'}}))
    assert ep.prepare_text(text, 'a') == (text, 'Vitamin-mi? MU-KOFOT.')
    assert ep.prepare_text(text, 'b') == (text, 'Vitamin-mi? MUKOFOT.')
    path.write_text(json.dumps({'*': {'vitaminmi':'vitami'}}))
    with pytest.raises(ValueError):
        ep.prepare_text(text, 'a')
