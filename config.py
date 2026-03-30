from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    app_name: str = "VoiceBot"
    asr_model_name: str = "small"
    intent_model_dir: Path = Path("models/intent_classifier")
    tts_language: str = "en"
    default_tts_rate: float = 1.0
    allowed_audio_extensions: tuple = ("wav",)
    max_audio_seconds: int = 120
    log_level: str = "INFO"

    model_config = {
        "env_file": ".env"
    }

settings = Settings()
