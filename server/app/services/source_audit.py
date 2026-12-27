"""Second listen for source speech. No network access, translation or TTS here."""
from __future__ import annotations

from collections import Counter
from bisect import bisect_right
from difflib import SequenceMatcher
from importlib.util import find_spec
import re
import unicodedata

import numpy as np

from app.core.config import ROOT, settings
from app.services.speaker_detection import read_clip


def tokens(text):
    text = unicodedata.normalize('NFKC', text.casefold())
    return re.findall(r'[^\W_]+', re.sub(r"['’‘ʻʼ]", '', text))


def overlap(a, b):
    return max(0., min(a['end'], b['end']) - max(a['start'], b['start']))


def _interval(start, end):
    return dict(start=round(float(start), 3), end=round(float(end), 3))


class LocalListener:
    """Load only installed weights, once per transcription job."""

    def __init__(self, path):
        import torch
        import whisper
        from whisper.tokenizer import LANGUAGES

        # Silero's import sets the process-wide torch thread count to one.
        threads = torch.get_num_threads()
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        self.detect = get_speech_timestamps
        self.vad = load_silero_vad(onnx=True)
        self.languages = LANGUAGES
        self.model = whisper.load_model(str(path), device='cpu')
        heads = getattr(whisper, '_ALIGNMENT_HEADS', {}).get(path.stem)
        if heads:
            self.model.set_alignment_heads(heads)
        self.cuda = False
        if settings.audio_device != 'cpu' and torch.cuda.is_available():
            if torch.cuda.mem_get_info()[0] > 2_000_000_000:
                try:
                    self.model.cuda()
                    self.cuda = True
                except torch.cuda.OutOfMemoryError:
                    self.model.cpu()
        self.model.eval()

    def regions(self, audio, offset):
        found = self.detect(audio, self.vad, sampling_rate=16000, threshold=.40,
                            min_speech_duration_ms=125, min_silence_duration_ms=210, speech_pad_ms=40)
        return [_interval(offset + s['start'] / 16000, offset + s['end'] / 16000) for s in found]

    def listen(self, audio, offset, language):
        import torch

        code = language.lower().split('-')[0]
        options = dict(language=code if code in self.languages else None, task='transcribe',
                       temperature=0., condition_on_previous_text=False, word_timestamps=True, verbose=None)
        try:
            result = self.model.transcribe(audio, fp16=self.cuda, **options)
        except torch.cuda.OutOfMemoryError:
            if not self.cuda:
                raise
            self.model.cpu()
            self.cuda = False
            result = self.model.transcribe(audio, fp16=False, **options)
        phrases = []
        for line in result['segments']:
            if (line['avg_logprob'] < -1 or line['compression_ratio'] > 2.4
                    or (line['no_speech_prob'] > .65 and line['avg_logprob'] < -.5)):
                continue
            words = []
            for w in line.get('words', []):
                begin = max(0., w['start'])
                end = min(len(audio) / 16000, w['end'])
                if end >= begin and tokens(w['word']):
                    words.append(dict(**_interval(offset + begin, offset + end),
                                      text=w['word'], confidence=round(float(w['probability']), 4)))
            if words and words[-1]['end'] > words[0]['start']:
                phrases.append(dict(words=words, language=result['language']))
        return phrases


def _groups(intervals, duration):
    """Keep adjacent dialogue together without passing a long silent movie to Whisper."""
    islands = []
    for item in sorted(intervals, key=lambda s: s['start']):
        start, end = item['start'], item['end']
        if islands and start < islands[-1][1]:
            islands[-1][1] = max(islands[-1][1], end)
        else:
            islands.append([start, end])
    windows = []
    for start, end in islands:
        if windows and start <= windows[-1][1] + 2.8 and end - windows[-1][0] <= 24:
            windows[-1][1] = max(end, windows[-1][1])
        else:
            while end - start > 24:
                windows.append([start, start + 22])
                start += 22
            windows.append([start, end])
    for n, (start, end) in enumerate(windows):
        left = max(0., start - .30)
        right = min(duration, end + .30)
        if n:
            left = max(left, (windows[n - 1][1] + start) / 2)
        if n + 1 < len(windows):
            right = min(right, (end + windows[n + 1][0]) / 2)
        if right > left:
            yield left, right


def _phrase(words, language):
    return dict(start=words[0]['start'], end=words[-1]['end'],
                text=''.join(w['text'] for w in words).strip(), language=language,
                confidence=round(float(np.mean([w['confidence'] for w in words])), 4))


def _review_groups(windows, local_groups, primary, regions):
    """Keep a complete cue in one review, even if decoding split it in two."""
    boundaries = [(a[1] + b[0]) / 2 for a, b in zip(windows, windows[1:])]
    # Joining the two readings prevents a partial sentence in the neighbouring
    # window from being treated as a new reply.
    crossed = set()
    for line in primary:
        i = bisect_right(boundaries, line['start'])
        while i < len(boundaries) and boundaries[i] < line['end']:
            crossed.add(i)
            i += 1
    cuts = [t for i, t in enumerate(boundaries) if i not in crossed]
    groups = [([], [], []) for _ in range(len(cuts) + 1)]
    for line in primary:
        groups[bisect_right(cuts, line['start'])][0].append(line)
    for (start, _), local in zip(windows, local_groups):
        groups[bisect_right(cuts, start)][1].extend(local)
    # A continuous stretch of speech can run through several Whisper clips.
    # Each clip must retain its own evidence of speech, including the edges.
    for region in regions:
        start, end = region['start'], region['end']
        i = bisect_right(cuts, start)
        while i < len(cuts) and cuts[i] < end:
            groups[i][2].append(_interval(start, cuts[i]))
            start = cuts[i]
            i += 1
        groups[i][2].append(_interval(start, end))
    return groups


def _align(lines, phrases, regions, events):
    """Anchor words across line breaks. Only move cues whose edges are well supported."""
    refs, owners = [], []
    for i, line in enumerate(lines):
        parts = tokens(line['text'])
        refs.extend(parts)
        owners.extend([i] * len(parts))
    heard, words = [], []
    for phrase in phrases:
        for w in phrase['words']:
            pieces = tokens(w['text'])
            heard.extend(pieces)
            words.extend([w] * len(pieces))
    matches = [[] for _ in lines]
    for a, b, size in SequenceMatcher(None, refs, heard, autojunk=False).get_matching_blocks():
        for k in range(size):
            idx, w = owners[a + k], words[b + k]
            line = lines[idx]
            if line['start'] - 4 <= w['start'] <= line['end'] + 4:
                matches[idx].append((a + k, w))
    positions = []
    cursor = 0
    for line, aligned in zip(lines, matches):
        count = len(tokens(line['text']))
        anchored = (aligned and aligned[0][0] == cursor and aligned[-1][0] == cursor + count - 1)
        cursor += count
        if not anchored or len(aligned) < max(2, count * .6):
            positions.append(None)
            continue
        first, last = aligned[0][1], aligned[-1][1]
        start, end = first['start'], last['end']
        if end <= start or min(first['confidence'], last['confidence']) < .45:
            positions.append(None)
            continue
        # Retain a short margin around syllables. Prefer nearby real voice boundaries.
        nearby = [s for s in regions if overlap(s, dict(start=start, end=end)) > .05]
        if not nearby:
            positions.append(None)
            continue
        if 0 < nearby[0]['start'] - start <= .9:
            start = max(start, nearby[0]['start'] - .07)
        elif abs(nearby[0]['start'] - start) < .35:
            start = nearby[0]['start']
        if abs(nearby[-1]['end'] - end) < .55:
            end = max(end, nearby[-1]['end'])
        moved = max(abs(start - line['start']), abs(end - line['end']))
        positions.append(_interval(start, end) if moved > .55 else None)

    for i, (line, proposed) in enumerate(zip(lines, positions)):
        if proposed is None:
            continue
        previous = lines[i - 1] if i else None
        following = (positions[i + 1] or lines[i + 1]) if i + 1 < len(lines) else None
        if ((previous and previous['end'] > proposed['start'] + .04)
                or (following and following['start'] < proposed['end'] - .04)):
            events.append(dict(kind='timing_conflict', before=dict(line), proposed=proposed))
            line['uncertain'] = True
            continue
        events.append(dict(kind='retimed', before=dict(line), after=proposed))
        line.update(proposed)


def _verify_gap(candidate, regions, lines, confirm, events):
    """Require speech activity and two consistent decodes before inserting a line."""
    def flag(reason, second=''):
        events.append(dict(kind='review_gap', reason=reason, candidate=candidate, second=second))

    if candidate['end'] <= candidate['start']:
        return
    # Whisper can attribute the preceding silence to the first word. A verified
    # pause lets us trim that margin without swallowing the previous reply.
    activity = [r for r in regions if overlap(candidate, r) >= .08]
    if not activity:
        return
    candidate = dict(candidate)
    if activity[0]['start'] - candidate['start'] > .12:
        candidate['start'] = activity[0]['start']
    if 0 < activity[-1]['end'] - candidate['end'] < .40:
        candidate['end'] = activity[-1]['end']
    for s in lines:
        if 0 < overlap(candidate, s) <= .05:
            if s['start'] < candidate['start']:
                candidate['start'] = s['end']
            elif s['end'] > candidate['end']:
                candidate['end'] = s['start']
    if any(overlap(candidate, s) > 0 for s in lines):
        return
    expected = tokens(candidate['text'])
    if not expected or candidate['confidence'] < .60:
        flag('low_confidence')
        return
    other = confirm(candidate)
    if (not other or tokens(other['text']) != expected or other['confidence'] < .65
            or other['language'] != candidate['language']):
        flag('unconfirmed', other['text'] if other else '')
        return
    if len(expected) == 1 and min(other['confidence'], candidate['confidence']) < .80:
        flag('short_reply')
        return
    item = dict(**_interval(candidate['start'], candidate['end']), text=candidate['text'],
                language=candidate['language'], uncertain=True)
    lines.append(item)
    events.append(dict(kind='recovered', after=dict(item), second=other['text']))


def reconcile(lines, phrases, regions, confirm, probe=None):
    """Work on copies. Never rewrite disputed wording or infer text from silence."""
    lines = [dict(s) for s in lines]
    events = []
    _align(lines, phrases, regions, events)
    for source in phrases:
        words = source['words']
        phrase = _phrase(words, source['language'])
        covering = [s for s in lines if overlap(phrase, s) > .05]
        if not covering:
            _verify_gap(phrase, regions, lines, confirm, events)
            continue
        local_tokens = tokens(phrase['text'])
        primary_tokens = [word for s in covering for word in tokens(s['text'])]
        matches = sum(m.size for m in SequenceMatcher(None, local_tokens, primary_tokens,
                                                       autojunk=False).get_matching_blocks())
        if matches < .5 * min(len(local_tokens), len(primary_tokens)):
            events.append(dict(kind='text_conflict', candidate=phrase,
                               primary=[s['text'] for s in covering]))
            for s in covering:
                s['uncertain'] = True

    # A missing reply can be attached to another sentence by the second recognizer.
    # Probe only distinct speech islands, never a partly covered vowel or a silence.
    for voice in regions:
        if any(overlap(voice, s) > .04 for s in lines):
            continue
        isolated = [(w, p['language']) for p in phrases for w in p['words']
                    if voice['start'] - .12 <= (w['start'] + w['end']) / 2 <= voice['end'] + .12]
        candidate = _phrase([w for w, _ in isolated], isolated[0][1]) if isolated else None
        if not candidate and probe and voice['end'] - voice['start'] <= 23:
            candidate = probe(voice)
        if candidate:
            if not any(overlap(candidate, e['candidate']) for e in events if e['kind'] == 'review_gap'):
                _verify_gap(candidate, regions, lines, confirm, events)
        if not any(overlap(voice, s) > .04 for s in lines):
            events.append(dict(kind='uncovered_voice', **voice))
    return sorted(lines, key=lambda s: (s['start'], s['end'])), events


def _original_files(root, context, stems):
    import soundfile as sf

    parts = context.results.get('extracting_audio', {}).get('output', {}).get('parts', [])
    if len(parts) != len(stems):
        return []
    originals = []
    folder = root / 'audio' / 'original'
    for part, (_, offset, duration) in zip(parts, stems):
        path = folder / part['file']
        if path.parent != folder or path.resolve() != path or not path.is_file():
            return []
        if abs(sf.info(path).duration - duration) > .1:
            return []
        originals.append((path, offset, duration))
    return originals


def _check_names(lines, phrases, confirm, events):
    """Recover a recurring two-part name misheard as ordinary words before a surname."""
    # Require one established spelling, two separate mentions in the local audio,
    # matching context on both sides, and a fresh reading from the original track.
    pair = re.compile(r"\b[A-Z][a-z]{3,}\s+[A-Z][a-z]{3,}\b")
    known = {m[0] for line in lines for m in pair.finditer(line['text'])}
    if not known:
        return

    def similar(a, b):
        return SequenceMatcher(None, a.casefold(), b.casefold()).ratio() >= .83

    mentions = []
    for p in phrases:
        words = p['words']
        for idx in range(1, len(words)):
            name = _phrase(words[idx-1:idx+1], p['language'])
            if pair.search(name['text']):
                mentions.append((name, words[:idx-1], _phrase(words, p['language'])))
    counts = Counter(tuple(tokens(m['text'])) for m, _, _ in mentions)
    for mention, prefix, full in mentions:
        heard = tokens(mention['text'])
        if len(heard) != 2 or counts[tuple(heard)] < 2 or not prefix:
            continue
        matches = [n for n in known if all(similar(a, b) for a, b in zip(tokens(n), heard))]
        if len(matches) != 1:
            continue
        spelling = matches[0]
        for line in lines:
            if overlap(line, mention) <= .1 or spelling in line['text']:
                continue
            # Require an anchored prefix and a matching surname. Never replace
            # another capitalized name, a number or an ambiguous person.
            parts = list(re.finditer(r"[^\W_]+", line['text']))
            leading = tokens(''.join(w['text'] for w in prefix))
            pos = len(leading)
            if (not leading or tokens(line['text'])[:pos] != leading
                    or [w[0].casefold() for w in parts[:pos]] != leading):
                continue
            ends = [i for i in range(pos + 1, min(len(parts), pos + 4)) if similar(parts[i][0], heard[1])]
            if len(ends) != 1:
                continue
            end = ends[0]
            if not all(m[0].isalpha() and m[0].islower() for m in parts[pos:end]):
                continue
            # Keep the rest of the sentence in the confirmation clip; cutting at a
            # comma can make a name sound like a number.
            second = confirm(full)
            alternative = tokens(second['text']) if second else []
            if (len(alternative) < pos + 2 or alternative[:pos] != leading
                    or not all(similar(a, b) for a, b in zip(alternative[pos:pos+2], heard))):
                events.append(dict(kind='name_conflict', before=dict(line), candidate=spelling,
                                   second=second['text'] if second else ''))
                line['uncertain'] = True
                continue
            text = line['text'][:parts[pos].start()] + spelling + line['text'][parts[end].end():]
            events.append(dict(kind='restored_name', before=dict(line), after=text, second=second['text']))
            line.update(text=text, uncertain=True)


def audit_source(root, context, stems, primary, duration):
    mode = settings.transcript_audit
    path = (ROOT / settings.transcript_whisper_path).resolve()
    if mode == 'off' or duration <= 0:
        return primary, dict(status='off', events=[])
    if not path.is_file() or not find_spec('whisper') or not find_spec('silero_vad'):
        if mode == 'required':
            raise RuntimeError('Install openai-whisper, silero-vad and the local Whisper weights')
        return primary, dict(status='unavailable', events=[])

    original = _original_files(root, context, stems)
    listener = LocalListener(path)
    regions = []
    original_only = []
    for left in range(0, int(np.ceil(duration)), 60):
        context.check_stop()
        start = max(0., left - 1.)
        end = min(duration, left + 61.)
        audio = read_clip(stems, start, end)
        detected = listener.regions(audio, start)
        for r in detected:
            if r['end'] <= left or r['start'] >= left + 60:
                continue
            if regions and r['start'] < regions[-1]['end']:
                regions[-1]['end'] = max(regions[-1]['end'], r['end'])
            else:
                regions.append(r)
        if original:
            # Separation can remove a quiet reply. Inspect the original independently,
            # but never turn a sound effect in the mix into a line on VAD evidence alone.
            raw = listener.regions(read_clip(original, start, end), start)
            for region in raw:
                if not left <= (region['start'] + region['end']) / 2 < left + 60:
                    continue
                if not .25 <= region['end'] - region['start'] <= 22:
                    continue
                if not any(overlap(region, s) for s in detected):
                    original_only.append(region)

    def listen_again(candidate, files, code, pad):
        context.check_stop()
        start = max(0., candidate['start'] - pad)
        end = min(duration, candidate['end'] + pad + .04)
        readings = listener.listen(read_clip(files, start, end), start, code)
        if not readings:
            return None
        return _phrase([w for p in readings for w in p['words']], readings[0]['language'])

    def confirm(candidate):
        return listen_again(candidate, original or stems, candidate['language'], .16)

    def probe(voice):
        return listen_again(voice, stems, language, .24)

    windows = list(_groups(regions + primary, duration))
    phrases = []
    language = context.doc.get('sourceLanguage', 'auto')
    if language == 'auto' and primary:
        language = Counter(i['language'] for i in primary).most_common(1)[0][0]
    local_groups = []
    for n, (start, end) in enumerate(windows):
        context.check_stop()
        context.report(65 + int(30 * n / len(windows)))
        audio = read_clip(stems, start, end)
        local = listener.listen(audio, start, language) if np.max(np.abs(audio)) > 0 else []
        local_groups.append(local)
        phrases.extend(local)

    # Local matching stays within a short portion of the movie, even with many repeated lines.
    output, events = [], []
    for group, local, spans in _review_groups(windows, local_groups, primary, regions):
        context.check_stop()
        merged, changes = reconcile(group, local, spans, confirm, probe)
        output.extend(merged)
        events.extend(changes)
    _check_names(output, phrases, confirm, events)
    for region in original_only:
        if any(overlap(region, line) for line in output):
            continue
        candidate = listen_again(region, original, language, .35)
        if not candidate or candidate['confidence'] < .65 or overlap(candidate, region) < .1:
            continue
        # Both readings here use the same unseparated signal. Keep as a review
        # candidate instead of automatically captioning background voices or music.
        events.append(dict(kind='original_only', candidate=candidate))
    output.sort(key=lambda s: (s['start'], s['end']))
    return output, dict(status='checked', model=path.stem, windows=len(windows),
                        confirmationSource='original' if original else 'dialogue',
                        speechIntervals=regions, events=events)

