import logging
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    evaluator_email: str = "evaluator@autoace.local"
    evaluator_password: str = "changeme"
    session_secret: str = "replace-with-a-long-random-string"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"
    data_dir: Path = Path("./data")
    upload_max_mb: int = 500
    # 5s avoids labeling ordinary agent/customer turn gaps as long silence on real calls.
    silence_seconds: float = 8.0
    overlap_seconds: float = 0.35
    noise_snr_db: float = 20.0
    clipping_ratio: float = 0.01
    enable_foundation_models: bool = True
    window_seconds: float = 3.0
    window_hop_seconds: float = 1.5
    max_ser_windows: int = 6
    # Opt-in only, unlike enable_foundation_models — faster-whisper/vaderSentiment are commented
    # out of requirements.txt by default, and this stays False until an operator installs the
    # extras *and* flips this flag, so the flag never claims a signal that isn't actually there.
    enable_transcription: bool = False
    whisper_model: str = "tiny.en"
    # Opt-in local Ollama LLM for transcript + acoustic-summary analysis. Off by default.
    # Requires a running Ollama daemon and a pulled small model (default llama3.2:1b).
    # On failure the pipeline falls back to lexicon/VADER text signal when a transcript exists.
    enable_ollama: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_timeout_s: float = 45.0
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def labeled_dir(self) -> Path:
        return self.data_dir / "labeled"

    @property
    def demo_dir(self) -> Path:
        return self.data_dir / "demo"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    logging.getLogger("autoace.config").info(
        "settings_loaded data_dir=%s foundation=%s transcription=%s ollama=%s ollama_model=%s "
        "silence_s=%.1f overlap_s=%.1f window_s=%.1f hop_s=%.1f",
        settings.data_dir,
        settings.enable_foundation_models,
        settings.enable_transcription,
        settings.enable_ollama,
        settings.ollama_model,
        settings.silence_seconds,
        settings.overlap_seconds,
        settings.window_seconds,
        settings.window_hop_seconds,
    )
    return settings


def ensure_dirs(settings: Settings | None = None) -> None:
    s = settings or get_settings()
    for path in (s.data_dir, s.upload_dir, s.work_dir, s.labeled_dir, s.demo_dir):
        path.mkdir(parents=True, exist_ok=True)
        logging.getLogger("autoace.config").debug("ensured_dir path=%s", path)


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
