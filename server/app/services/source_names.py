"""Resolve personal names from this movie's own transcript and timed audio."""
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata


# Keep apostrophes and hyphens inside a name and the original character offsets
# for editing. The spelling that goes back to the transcript is never folded.
WORD = re.compile(r"[^\W_]+(?:['’‘ʻʼ‐‑-][^\W_]+)*")
MAX_PARTS = 4
CONTRACTION = re.compile(r"I['’](?:m|d|ll|ve)\Z")


def _key(text):
    return re.sub(r"['’‘ʻʼ‐‑-]", '', unicodedata.normalize('NFKC', text).casefold())


def _keys(text):
    return tuple(_key(m[0]) for m in WORD.finditer(text))


def _similar(a, b):
    return a == b or (min(len(a), len(b)) >= 4 and
                      SequenceMatcher(None, a, b).ratio() >= .83)


@dataclass
class Reading:
    line: dict
    clip: dict
    parts: list
    source: tuple
    heard: tuple
    forms: list
    scores: list


def _readings(lines, phrases):
    """Compare only words from the same time, even for repeated dialogue."""
    first = 0
    for line in sorted(lines, key=lambda s: s['start']):
        while first < len(phrases) and phrases[first]['words'][-1]['end'] <= line['start']:
            first += 1
        for i in range(first, len(phrases)):
            phrase = phrases[i]
            words = phrase['words']
            if words[0]['start'] >= line['end']:
                break
            forms, scores = [], []
            for w in words:
                if line['start'] - .10 <= (w['start'] + w['end']) / 2 <= line['end'] + .10:
                    for m in WORD.finditer(w['text']):
                        forms.append(m[0])
                        scores.append(w['confidence'])
            if not forms:
                continue
            clip = dict(start=words[0]['start'], end=words[-1]['end'],
                        language=phrase['language'], text=''.join(w['text'] for w in words).strip())
            yield Reading(line, clip, list(WORD.finditer(line['text'])), _keys(line['text']),
                          tuple(map(_key, forms)), forms, scores)


def _candidates(r, hints):
    """A hint must occur verbatim. Older transcripts have no personNames field."""
    text = r.line['text']
    for i, part in enumerate(r.parts):
        capitalized = True
        for j in range(i, min(i + MAX_PARTS, len(r.parts))):
            word = r.parts[j][0]
            if not _key(word).isalpha() or (j > i and not text[r.parts[j-1].end():r.parts[j].start()].isspace()):
                break
            capitalized = (capitalized and word[0].isupper() and len(_key(word)) >= 2
                           and not CONTRACTION.fullmatch(word))
            spelling = text[part.start():r.parts[j].end()]
            if spelling in hints:
                yield i, j + 1, spelling, True
            elif capitalized:
                # A sentence-initial capital or an abbreviated title alone
                # is not evidence of a name. Keep parts of complete names.
                internal = i > 0 and not re.search(r'[.!?]\s*$', text[:part.start()])
                title = len(word) <= 3 and text[r.parts[j].end():].startswith('. ')
                if j > i or (internal and not title):
                    yield i, j + 1, spelling, False


def _catalogue(readings, hints):
    """Map a local pronunciation's transcript to independently observed spellings."""
    known = defaultdict(dict)
    for r in readings:
        if r.line.get('uncertain'):
            continue
        for i, end, spelling, explicit in _candidates(r, hints):
            size = end - i
            # A matching name must actually occur in the local reading of this
            # cue. Require exact spelling on short parts to keep names distinct.
            for pos in range(len(r.heard) - size + 1):
                local = r.heard[pos:pos+size]
                if not explicit and not all(x[0].isupper() for x in r.forms[pos:pos+size]):
                    continue
                if min(r.scores[pos:pos+size]) < .50:
                    continue
                if not all(_similar(a, b) for a, b in zip(r.source[i:end], local)):
                    continue
                spans = [(0, size)]
                if size > 1:
                    spans.extend([(0, 1), (size - 1, 1)])
                for offset, length in spans:
                    a, b = i + offset, pos + offset
                    form = spelling if length == size else r.parts[a][0]
                    bucket = known[local[offset:offset+length]]
                    key = r.source[a:a+length]
                    if key not in bucket or (explicit and not bucket[key]['explicit']):
                        bucket[key] = dict(name=form, heardAs=' '.join(r.forms[b:b+length]),
                                           start=r.line['start'], end=r.line['end'], explicit=explicit)
                break
    return known


def _target(r, pos, size):
    """Only the name may differ. Keep all context and punctuation intact."""
    stop = len(r.source) - (len(r.heard) - pos - size)
    if (not pos < stop <= pos + size + 2 or r.source[:pos] != r.heard[:pos]
            or r.source[stop:] != r.heard[pos+size:]):
        return None
    old = r.parts[pos:stop]
    if not all(_key(m[0]).isalpha() for m in old):
        return None
    text = r.line['text']
    for a, b in zip(old, old[1:]):
        gap = text[a.end():b.start()]
        if gap.isspace():
            continue
        # Speech recognition may leave a space after a name's apostrophe.
        if not (len(a[0]) == 1 and re.fullmatch(r"['’‘ʻʼ]\s+", gap)
                and ''.join(r.source[pos:stop]) == ''.join(r.heard[pos:pos+size])):
            return None
    return old


def _confirmed(second, r, pos, size):
    if (not second or second['confidence'] < .65 or
            second['language'] != r.clip['language']):
        return False
    # Verify the name at its location, not some other mention in the clip.
    expected = r.heard[max(0, pos-1):pos+size+1]
    actual = _keys(second['text'])
    return sum(actual[i:i+len(expected)] == expected for i in range(len(actual))) == 1


def _proposal(r, known):
    """Look for the longest supported name first, then try standalone names."""
    for size in range(min(MAX_PARTS, len(r.heard)), 0, -1):
        for pos in range(len(r.heard) - size + 1):
            heard = r.heard[pos:pos+size]
            entries = known.get(heard)
            if not entries:
                continue
            old = _target(r, pos, size)
            if not old:
                continue
            original = tuple(_key(m[0]) for m in old)
            if original in entries or original == heard:
                continue
            choices = [e for e in entries.values() if e['end'] <= r.line['start']
                       or e['start'] >= r.line['end']]
            if not choices:
                continue

            # Compare only the disputed part. Never drop surrounding words
            # when the proposed name is already present.
            left, right = original, heard
            while left and right and (left[-1] == right[-1] or
                                      (len(right) > 1 and _similar(left[-1], right[-1]))):
                left, right = left[:-1], right[:-1]
            while left and right and (left[0] == right[0] or
                                      (len(right) > 1 and _similar(left[0], right[0]))):
                left, right = left[1:], right[1:]
            if not left or not right:
                continue
            anchored = len(right) < size
            if not anchored and size == len(r.heard):
                continue
            a, b = ''.join(left), ''.join(right)
            if not anchored and not _similar(a, b):
                continue
            reason = None
            if len(entries) != 1:
                reason = 'ambiguous_spelling'
            elif any(m[0][0].isupper() and _key(m[0]) not in heard for m in old) and a != b:
                reason = 'different_name'
            elif anchored and SequenceMatcher(None, a, b).ratio() < .5:
                reason = 'weak_match'
            elif min(r.scores[pos:pos+size]) < (.50 if anchored else .75):
                reason = 'weak_reading'
            elif not choices[0]['explicit'] and not all(x[0].isupper() for x in r.forms[pos:pos+size]):
                reason = 'weak_reading'
            return pos, size, old, choices, reason
    return None


def check_names(lines, phrases, confirm, events, person_names=()):
    """Learn before editing, so a proposed change can never teach another one."""
    readings = list(_readings(lines, phrases))
    known = _catalogue(readings, set(person_names))
    handled = set()
    for r in readings:
        if id(r.line) in handled or r.source == r.heard:
            continue
        proposal = _proposal(r, known)
        if not proposal:
            continue
        pos, size, old, choices, reason = proposal
        second = None
        if not reason:
            second = confirm(r.clip)
            if not _confirmed(second, r, pos, size):
                reason = 'unconfirmed'
        event = dict(before=dict(r.line), second=second['text'] if second else '',
                     candidates=[e['name'] for e in choices])
        if reason:
            events.append(dict(kind='name_conflict', reason=reason, **event))
        else:
            text = r.line['text']
            replacement = text[:old[0].start()] + choices[0]['name'] + text[old[-1].end():]
            events.append(dict(kind='restored_name', after=replacement,
                               referenceStart=choices[0]['start'], **event))
            r.line['text'] = replacement
        r.line['uncertain'] = True
        handled.add(id(r.line))
    return [e for entries in known.values() for e in entries.values()]
