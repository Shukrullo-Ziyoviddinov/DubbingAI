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
    hf_token: SecretStr = SecretStr("")
    gemini_free_project_confirmed: bool = False
    gemini_min_interval_seconds: float = Field(2, ge=0, le=3600)
    gemini_parallel_requests: int = Field(3, ge=1, le=4)
    gemini_cuda_verifier: bool = True
    gemini_translation_model: str = ""
    gemini_qc_model: str = ""
    gemini_transcription_model: str = ""
    transcript_audit: Literal["auto", "required", "off"] = "auto"
    transcript_whisper_path: Path = Path("ai_models/whisper/small.pt")
    gemini_analysis_model: str = ""
    gemini_tts_model: str = ""
    tts_provider: Literal["gemini", "navoiy", "elevenlabs"] = "gemini"
    elevenlabs_api_key: SecretStr = SecretStr("")
    elevenlabs_parallel_requests: int = Field(2, ge=1, le=4)
    navoiy_model_dir: Path = Path("ai_models/navoiy-tts")
    navoiy_cuda_graph: bool = True
    navoiy_flow_graph: bool = True
    navoiy_cuda_verifier: bool = True
    navoiy_base_model_dir: Path = Path("ai_models/CosyVoice2-0.5B")
    navoiy_cosyvoice_dir: Path = Path("ai_models/CosyVoice")
    navoiy_verification: Literal["auto", "required", "off"] = "auto"
    navoiy_verifier_dir: Path = Path("ai_models/uzbek-ctc")
    navoiy_lexicon: Path = Path("pronunciation_uz.json")
    gemini_tts_max_takes: int = Field(2, ge=1, le=5)
    tts_verification: Literal["auto", "required", "off"] | None = None
    tts_lexicon: Path | None = None
    tts_verifier_dir: Path | None = None
    navoiy_max_takes: int = Field(5, ge=2, le=5)
    audio_device: Literal["auto", "cpu", "cuda"] = "auto"
    audio_separator_provider: str = "local"
    audio_separator_model: str = ""
    frame_analysis_mode: str = "optimized"
    max_analysis_frames: int = Field(120,ge=1,le=500)
    frame_max_dimension: int = Field(768,ge=128,le=1536)
    frame_max_bytes: int = Field(200000,ge=10000,le=1000000)
    scene_threshold: float = Field(27,gt=0,le=255)
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    temp_dir: Path = Path("temp")
    model_dir: Path = Path("ai_models")
    max_upload_size_mb: PositiveInt = 10000
    max_concurrent_jobs: int = Field(1, ge=1, le=1)
    file_retention_hours: PositiveInt = 24
    api_access_token: SecretStr = SecretStr("")
    admin_password: SecretStr = SecretStr("")
    rate_limit_per_minute: int = Field(120, ge=10, le=10000)
    log_level: Literal["DEBUG","INFO","WARNING","ERROR"] = "INFO"


settings = Settings()

