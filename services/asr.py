import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


class ASRService:
    def __init__(self, model_name: str = "small", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = self._load_model()

    def _load_model(self):
        try:
            import whisper
        except ImportError as exc:
            logger.exception("whisper package is required for ASR")
            raise RuntimeError("Install the whisper package before running ASR") from exc

        logger.info("Loading Whisper ASR model: %s", self.model_name)
        return whisper.load_model(self.model_name, device=self.device)

    def transcribe(self, audio_path: str, language: str = "en") -> Dict[str, str]:
        source = Path(audio_path)
        if not source.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info("Transcribing audio file %s", audio_path)
        result = self.model.transcribe(str(source), language=language, fp16=False)
        text = result.get("text", "").strip()
        return {
            "text": text,
            "language": result.get("language", language),
            "segments": len(result.get("segments", [])),
        }
