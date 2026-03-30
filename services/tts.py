import io
import logging
from typing import BinaryIO

from gtts import gTTS
from pydub import AudioSegment

logger = logging.getLogger(__name__)


class TTSService:
    def __init__(self, language: str = "en", sample_rate: int = 22050):
        self.language = language
        self.sample_rate = sample_rate

    def synthesize(self, text: str, rate: float = 1.0) -> BinaryIO:
        if not text.strip():
            raise ValueError("TTS text must not be empty")

        logger.info("Synthesizing text to speech with rate=%s", rate)
        mp3_buffer = io.BytesIO()
        tts = gTTS(text=text, lang=self.language)
        tts.write_to_fp(mp3_buffer)
        mp3_buffer.seek(0)

        audio = AudioSegment.from_file(mp3_buffer, format="mp3")
        if rate != 1.0:
            new_frame_rate = int(audio.frame_rate * rate)
            audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_frame_rate}).set_frame_rate(self.sample_rate)

        wav_buffer = io.BytesIO()
        audio.export(wav_buffer, format="wav")
        wav_buffer.seek(0)
        return wav_buffer
