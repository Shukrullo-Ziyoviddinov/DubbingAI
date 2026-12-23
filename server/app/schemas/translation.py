"""Provider-independent contracts for dialogue adaptation and review."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class GlossaryEntry(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str = Field(min_length=1,max_length=200)
    target: str = Field(min_length=1,max_length=200)
    kind: Literal['name','term','phrase']


class TranslatedLine(BaseModel):
    model_config = ConfigDict(extra='forbid')
    segmentId: str
    addressee: str = Field(default='', max_length=200)
    text: str = Field(min_length=1,max_length=10000)
    annotatedText: str = Field(default='', max_length=10000)
    adaptationNote: str = Field(max_length=1000)
    needsReview: bool


class TranslationBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    lines: list[TranslatedLine] = Field(max_length=20)
    glossary: list[GlossaryEntry] = Field(max_length=200)


class ReviewLine(BaseModel):
    model_config = ConfigDict(extra='forbid')
    segmentId: str
    approved: bool
    correctedText: str = Field(min_length=1,max_length=10000)
    annotatedText: str = Field(default='', max_length=10000)
    issues: list[str] = Field(max_length=20)


class TranslationReview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    lines: list[ReviewLine] = Field(max_length=20)


def validate_coverage(lines, segments):
    expected = [s['id'] for s in segments]
    actual = [line.segmentId for line in lines]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError('Translation must cover every segment exactly once')
    if any(not (getattr(line,'text',None) or getattr(line,'correctedText','')).strip() for line in lines):
        raise ValueError('Empty translated dialogue')


def duration_advisory(text, seconds, characters_per_second=14):
    if seconds <= 0:
        raise ValueError('Invalid dialogue duration')
    estimated = len(''.join(text.split())) / characters_per_second
    return dict(estimatedSpeechSeconds=round(estimated,3),
                timingRisk=estimated>seconds*1.2, requiresAudioTimingCheck=True)
