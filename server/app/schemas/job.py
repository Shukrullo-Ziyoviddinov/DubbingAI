from datetime import datetime, UTC, timedelta
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field
from app.core.config import settings


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sourceLanguage: str = Field("auto", pattern="^(auto|[a-z]{2})$")
    targetLanguage: str = Field("uz", pattern="^[a-z]{2}$")


class Job(JobInput):
    jobId: str
    status: Literal["created","uploading","uploaded","queued","processing","completed","failed","cancelled","expired"] = "created"
    progress: int = Field(0, ge=0, le=100)
    currentStage: str = "created"
    originalFileName: str = ""
    inputFileKey: str | None = None
    outputFileKey: str | None = None
    durationSeconds: float = 0
    estimatedCost: float | None = None
    actualCost: float | None = None
    error: str | None = None
    createdAt: datetime
    updatedAt: datetime
    expiresAt: datetime

    @classmethod
    def create(cls, data: JobInput):
        now = datetime.now(UTC)
        return cls(**data.model_dump(), jobId=str(uuid4()), createdAt=now, updatedAt=now,
                   expiresAt=now + timedelta(hours=settings.file_retention_hours))
