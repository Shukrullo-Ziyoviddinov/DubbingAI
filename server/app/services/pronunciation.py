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
    path = ROOT / (settings.tts_lexicon or settings.navoiy_lexicon)
    pattern, entries = _lexicon(path.read_text(encoding='utf-8-sig') if path.is_file() else '{}')
    if not pattern:
        return text
    parts = re.split(r'(\[[^\]]+\])', text.translate(APOSTROPHES))
    for index in range(0, len(parts), 2):
        parts[index] = pattern.sub(lambda m: entries[m[0].casefold()], parts[index])
    return ''.join(parts)


_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*'?", re.I | re.ASCII)
_UNIT = re.compile(r"o'|g'|sh|ch|ng(?!')|[a-z]", re.I | re.ASCII)


def words(text: str) -> list[str]:
    value = TAG.sub(' ', text).casefold().translate(APOSTROPHES)
    return _WORD.findall(value)


def alternate_case(text: str, report: dict) -> str:
    """Change tokenization only at the disputed words. Do not respell the script."""
    issues = report.get('letterIssues', [])
    # Start with lost endings and consonants. Changing several neighbouring
    # words at once can disturb the pronunciation of an already clear name.
    targets = {x['wordIndex'] for x in issues
               if x['unit'] in ('q', "g'", 'r') or x['position'] == len(_units(x['word']))}
    if not targets:
        targets = {x['wordIndex'] for x in issues}
    if not targets or report.get('missingWords'):
        return text
    visible = TAG.sub(lambda m: ' ' * len(m[0]), text)
    chars = list(text)
    for i, m in enumerate(_WORD.finditer(visible)):
        if i not in targets:
            continue
        # Unit positions count sh, ch, ng, o‘ and g‘ as one sound each.
        positions = {x['position'] for x in issues if x['wordIndex'] == i and x['unit'] in ('q', "g'")}
        if positions:
            for pos, part in enumerate(_UNIT.finditer(m[0]), 1):
                if pos in positions:
                    offset = m.start() + part.start()
                    chars[offset] = chars[offset].swapcase()
        elif m[0][0].isupper():
            chars[m.start()] = chars[m.start()].swapcase()
    return ''.join(chars)


def _units(text: str) -> list[str]:
    return _UNIT.findall(text)


def _unit_edits(a, b):
    """Use the same minimum-cost alignment for the score and the letter locations."""
    if a == b:
        return 0, []
    prev = list(range(len(b) + 1))
    path = []
    for i, left in enumerate(a, 1):
        row = [i]
        actions = bytearray(len(b) + 1)
        for j, right in enumerate(b, 1):
            replace = prev[j - 1] + (left != right)
            delete = prev[j] + 1
            insert = row[-1] + 1
            value = min(replace, delete, insert)
            row.append(value)
            actions[j] = 0 if value == replace else 1 if value == delete else 2
        path.append(actions)
        prev = row
    i, j = len(a), len(b)
    edits = []
    while i:
        action = path[i-1][j] if j else 1
        if action == 2:
            j -= 1
            continue
        i -= 1
        if action == 1:
            edits.append((i, ''))
        else:
            j -= 1
            if a[i] != b[j]:
                edits.append((i, b[j]))
    return prev[-1], edits[::-1]


def compare_text(expected: str, recognized: str, *, weak_letters=()) -> dict:
    """Spelling differences are hints, not assertions about spoken phonemes."""
    script, heard = words(expected), words(recognized)
    left = [unit for word in script for unit in _units(word)]
    right = []
    for word in heard:
        for unit in _units(word):
            # In "qo‘ng‘iroq" the n belongs before g‘. If the apostrophe
            # disappears, do not let an apparent ng hide that substitution.
            if unit == 'ng' and left[len(right):len(right)+2] == ['n', "g'"]:
                right.extend(('n', 'g'))
            else:
                right.append(unit)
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
    distance, edits = _unit_edits(left, right)
    omissions, issues = [], []
    if edits:
        owners = [(index, pos) for index, word in enumerate(script)
                  for pos, _ in enumerate(_units(word), 1)]
        weak = {(item['wordIndex'], item['position']) for item in weak_letters}
        for i, got in edits:
            index, pos = owners[i]
            unit = left[i]
            if not got:
                omissions.append(dict(word=script[index], unit=unit, atEnd=i == len(left) - 1))
            # CTC positions count characters, while sh, ch, g‘ etc. each count as one unit.
            supported = weak and (index, 1 + sum(map(len, _units(script[index])[:pos-1]))) in weak
            if supported or not got or unit not in ('a', 'e', 'i', 'o', 'u') or got == "o'":
                issues.append(dict(word=script[index], wordIndex=index, position=pos,
                                   unit=unit, heard=got))
    return dict(expected=' '.join(script), recognized=' '.join(heard),
                unitErrors=distance, unitCount=len(left),
                errorRate=round(distance / max(1, len(left)), 4),
                missingWords=missing, extraWords=extra, differences=changes,
                omittedUnits=omissions, letterIssues=issues)

