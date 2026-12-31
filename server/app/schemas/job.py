from datetime import datetime, UTC, timedelta
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field
from app.core.config import settings


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sourceLanguage: str = Field("auto", pattern="^(auto|[a-z]{2})$")
    targetLanguage: str = Field("uz", pattern="^[a-z]{2}$")
    ttsProvider: Literal["gemini", "navoiy", "elevenlabs"] = "gemini"
    elevenlabsVoices: dict[Literal["male", "female"], list[str]] = Field(default_factory=dict)
    navoiyVoices: dict[str, str | list[str]] = Field(default_factory=dict)


class AudioTrack(BaseModel):
    index: int
    language: str
    codec: str
    channels: int
    layout: str
    sampleRate: int
    bitrate: int | None = None
    default: bool = False


class VideoInfo(BaseModel):
    width: int
    height: int
    codec: str
    audioTracks: int
    tracks: list[AudioTrack] = Field(default_factory=list)
    sizeBytes: int


class Job(JobInput):
    video: VideoInfo | None = None
    selectedTrack: int | None = None
    audio: dict | None = None
    stems: dict | None = None
    transcript: dict | None = None
    speakers: dict | None = None
    frames: dict | None = None
    emotions: dict | None = None
    translation: dict | None = None
    tts: dict | None = None
    sync: dict | None = None
    mix: dict | None = None
    qc: dict | None = None
    export: dict | None = None
    keepOriginalAudio: bool = False
    voiceAssignments: dict = Field(default_factory=dict)
    voiceRevision: int = 0
    jobId: str
    status: Literal["created","uploading","uploaded","queued","processing","ready","completed","failed","cancelled","expired"] = "created"
    cancelRequested: bool = False
    queuedAt: datetime | None = None
    progress: int = Field(0, ge=0, le=100)
    stageProgress: int = Field(0, ge=0, le=100)
    attempt: int = 0
    retryAt: datetime | None = None
    currentStage: str = "created"
    originalFileName: str = ""
    inputFileKey: str | None = None
    outputFileKey: str | None = None
    r2Input: dict | None = None
    r2Output: dict | None = None
    durationSeconds: float = 0
    estimatedCost: float | None = None
    actualCost: float | None = None
    tariffEquivalentCost: float | None = None
    billingMode: str = 'free'
    knownCost: float = 0
    costComplete: bool = False
    audioSeconds: float = 0
    requests: int = 0
    error: str | None = None
    createdAt: datetime
    updatedAt: datetime
    expiresAt: datetime
    downloadConfirmedAt: datetime | None = None
    purgeAt: datetime | None = None

    @classmethod
    def create(cls, data: JobInput):
        now = datetime.now(UTC)
        return cls(**data.model_dump(), jobId=str(uuid4()), createdAt=now, updatedAt=now,
                   expiresAt=now + timedelta(hours=settings.file_retention_hours))
