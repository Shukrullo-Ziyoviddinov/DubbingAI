"""Keep the script, the verifier target and Eleven's pronunciation cues separate."""
import json
import re

from app.core.config import ROOT
from app.services.uzbek_dialogue import APOSTROPHES

DICTIONARY = ROOT / 'eleven_pronunciation.json'
_WORD = re.compile(r"\w+(?:['‘’ʼʻ`´]\w+)*")
_SPELLING = {
    "doringgizni": "doringizni",
    "o'g'zing": "og‘zing",
    "buruning": "burning",
    "emasku san": "emassan-ku",
}
_FIX = re.compile(r"\bemasku san\b|" + _WORD.pattern, re.I)
_LATIN = str.maketrans({
    'а':'a', 'б':'b', 'в':'v', 'г':'g', 'д':'d', 'е':'e', 'ё':'yo', 'ж':'j',
    'з':'z', 'и':'i', 'й':'y', 'к':'k', 'л':'l', 'м':'m', 'н':'n', 'о':'o',
    'п':'p', 'р':'r', 'с':'s', 'т':'t', 'у':'u', 'ф':'f', 'х':'x', 'ч':'ch',
    'ш':'sh', 'э':'e', 'ю':'yu', 'я':'ya', 'ў':"o'", 'қ':'q', 'ғ':"g'", 'ҳ':'h',
})
_CASES = ('нинг', 'ни', 'га', 'да', 'дан')
_STRESS = str.maketrans('áéíóú', 'aeiou')


def _replace(match, rules):
    word = match[0]
    replacement = rules.get(word.translate(APOSTROPHES).lower())
    if not replacement:
        return word
    if word.isupper():
        return replacement.upper()
    if word[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def correct_spelling(script):
    return _FIX.sub(lambda m: _replace(m, _SPELLING), script)


def prepare_text(script, voice):
    target = correct_spelling(script)
    if not DICTIONARY.is_file():
        return target, target
    data = json.loads(DICTIONARY.read_text(encoding='utf-8-sig'))
    rules = {}
    for group in ('*', voice):
        for key, value in data.get(group, {}).items():
            # Only accept equivalent spellings. Never pass arbitrary tags to TTS.
            key = key.translate(APOSTROPHES).lower()
            if (not isinstance(value, str) or not _WORD.fullmatch(key)
                    or re.sub('[- ]', '', value).translate(APOSTROPHES).translate(_LATIN).translate(_STRESS) != key
                    or not all(_WORD.fullmatch(part) for part in re.split('[- ]', value))):
                raise ValueError('ElevenLabs talaffuz lug‘atida xato')
            rules[key] = value
    # Expand only opted-in names, never partial matches inside unrelated words.
    for name in data.get('$names', []):
        if name not in rules:
            continue
        cyrillic = re.fullmatch('[а-яёғқўҳ]+', rules[name])
        for suffix in _CASES:
            latin = suffix.translate(_LATIN)
            rules.setdefault(name + latin, rules[name] + (suffix if cyrillic else latin))
    spoken = _WORD.sub(lambda m: _replace(m, rules), target)
    # Keep the final vowel distinct before the next vowel, without altering the script.
    for word, stems in data.get('$pauses', {}).items():
        if word in rules.values() and stems:
            following = '|'.join(map(re.escape, stems))
            pattern = rf'\b{re.escape(word)}(?=\s+(?:{following})\w*\b)'
            spoken = re.sub(pattern, r'\g<0>,', spoken, flags=re.I)
    return target, spoken
