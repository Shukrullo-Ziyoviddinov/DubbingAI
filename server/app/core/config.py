from pathlib import Path
from typing import Literal
from pydantic import SecretStr, PositiveInt, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", hide_input_in_errors=True)
    app_name: str = "AI Dubbing"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    frontend_url: str = "http://localhost:5173"
    mongodb_uri: SecretStr = SecretStr("")
    mongodb_database: Literal["dubbing"] = "dubbing"
    mongodb_jobs_collection: Literal["jobs"] = "jobs"
    storage_provider: Literal["local", "r2"] = "local"
    r2_account_id: str = ""
    r2_access_key_id: SecretStr = SecretStr("")
    r2_secret_access_key: SecretStr = SecretStr("")
    r2_bucket_name: str = ""
    r2_endpoint_url: str = ""
    gemini_api_key: SecretStr = SecretStr("")
    gemini_free_project_confirmed: bool = False
    gemini_min_interval_seconds: float = Field(2, ge=0, le=3600)
    gemini_translation_model: str = ""
    gemini_qc_model: str = ""
    openai_api_key: SecretStr = SecretStr("")
    gemini_transcription_model: str = ""
    gemini_analysis_model: str = ""
    gemini_tts_model: str = ""
    openai_translation_model: str = ""
    openai_qc_model: str = ""
    audio_device: Literal["auto", "cpu", "cuda"] = "auto"
    audio_separator_provider: str = "local"
    audio_separator_model: str = ""
    frame_analysis_mode: str = "optimized"
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    temp_dir: Path = Path("temp")
    model_dir: Path = Path("ai_models")
    max_upload_size_mb: PositiveInt = 10000
    max_concurrent_jobs: int = Field(1, ge=1, le=1)
    file_retention_hours: PositiveInt = 24
    log_level: Literal["DEBUG","INFO","WARNING","ERROR"] = "INFO"


settings = Settings()

