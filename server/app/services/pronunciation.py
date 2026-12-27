"""Uzbek pronunciation overrides and script-to-ASR comparison."""
import json
import re
from difflib import SequenceMatcher
from functools import lru_cache

from app.core.config import ROOT, settings
from app.services.uzbek_dialogue import APOSTROPHES, TAG


@lru_cache(maxsize=4)
def _lexicon(raw: str):
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('NAVOIY_LEXICON must be a JSON object')
    entries = {}
    for original, replacement in data.items():
        if not isinstance(replacement, str):
            raise ValueError('Each pronunciation must be a string')
        key = original.strip().translate(APOSTROPHES).casefold()
        spoken = replacement.strip().translate(APOSTROPHES)
        if not re.fullmatch(r"[\w']+(?:[ -][\w']+)*", key) or not re.fullmatch(
                r"[a-zA-Z]+(?:[' -][a-zA-Z]+)*'?", spoken):
            raise ValueError(f'Invalid pronunciation entry: {original!r}')
        entries[key] = spoken
    if not entries:
        return None, entries
    alternatives = '|'.join(re.escape(k) for k in sorted(entries, key=len, reverse=True))
    return re.compile(r"(?<![\w'])(?:" + alternatives + r")(?![\w'])", re.I), entries


def pronunciation_text(text: str) -> str:
    """One pass over whole words outside control tags. Leave the script untouched."""
    path = ROOT / settings.navoiy_lexicon
    pattern, entries = _lexicon(path.read_text(encoding='utf-8-sig') if path.is_file() else '{}')
    if not pattern:
        return text
    parts = re.split(r'(\[[^\]]+\])', text.translate(APOSTROPHES))
    for index in range(0, len(parts), 2):
        parts[index] = pattern.sub(lambda m: entries[m[0].casefold()], parts[index])
    return ''.join(parts)


def words(text: str) -> list[str]:
    value = TAG.sub(' ', text).casefold().translate(APOSTROPHES)
    return re.findall(r"[a-z]+(?:'[a-z]+)*'?", value)


def _units(text: str) -> list[str]:
    return re.findall(r"o'|g'|sh|ch|ng|[a-z]", text)


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (left != right)))
        prev = row
    return prev[-1]


def compare_text(expected: str, recognized: str) -> dict:
    """Spelling differences are hints, not assertions about spoken phonemes."""
    script, heard = words(expected), words(recognized)
    left = [unit for word in script for unit in _units(word)]
    right = [unit for word in heard for unit in _units(word)]
    missing, extra, changes = [], [], []
    if left != right:
        for op, a, b, c, d in SequenceMatcher(None, script, heard, autojunk=False).get_opcodes():
            if op == 'equal':
                continue
            before, after = script[a:b], heard[c:d]
            if _units(''.join(before)) == _units(''.join(after)):
                continue
            if op == 'delete':
                missing.extend(before)
            elif op == 'insert':
                extra.extend(after)
            else:
                changes.append({'expected': ' '.join(before), 'heard': ' '.join(after)})
    distance = _edit_distance(left, right)
    omissions = []
    if distance:
        owners = [word for word in script for _ in _units(word)]
        for op, a, b, _, _ in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
            if op == 'delete':
                omissions.extend(dict(word=owners[i], unit=left[i], atEnd=i == len(left) - 1)
                                 for i in range(a, b))
    return dict(expected=' '.join(script), recognized=' '.join(heard),
                unitErrors=distance, unitCount=len(left),
                errorRate=round(distance / max(1, len(left)), 4),
                missingWords=missing, extraWords=extra, differences=changes, omittedUnits=omissions)

