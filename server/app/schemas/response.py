from pydantic import BaseModel


class Health(BaseModel):
    backend: str = "ok"
    mongodb: str
    maxUploadSizeMB: int
