import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from config import settings
from services.asr import ASRService
from services.intent import IntentClassificationService
from services.response import ResponseService
from services.tts import TTSService

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=settings.log_level,
)
logger = logging.getLogger("voicebot")

app = FastAPI(title=settings.app_name)

asr_service = ASRService(model_name=settings.asr_model_name)
intent_service = IntentClassificationService(model_dir=settings.intent_model_dir)
response_service = ResponseService()
tts_service = TTSService(language=settings.tts_language)


class TextPayload(BaseModel):
    text: str


class SynthesisPayload(BaseModel):
    text: str
    rate: Optional[float] = settings.default_tts_rate


def _validate_audio_file(upload_file: UploadFile) -> str:
    filename = upload_file.filename or "audio.wav"
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in settings.allowed_audio_extensions:
        raise HTTPException(status_code=415, detail="Only WAV audio files are supported")
    return extension


def _save_upload_file(upload_file: UploadFile) -> str:
    extension = _validate_audio_file(upload_file)
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{extension}") as temp_file:
        shutil.copyfileobj(upload_file.file, temp_file)
        temp_path = temp_file.name
    logger.debug("Saved uploaded file to %s", temp_path)
    return temp_path


@app.exception_handler(Exception)
async def global_exception_handler(_, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "message": str(exc)},
    )


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    audio_path = _save_upload_file(audio)
    try:
        result = asr_service.transcribe(audio_path)
        return result
    finally:
        os.remove(audio_path)


@app.post("/predict-intent")
async def predict_intent(payload: TextPayload):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text payload must not be empty")
    return intent_service.classify(payload.text)


@app.post("/generate-response")
async def generate_response(payload: TextPayload):
    classification = intent_service.classify(payload.text)
    intent = classification.get("intent", "unknown")
    response_text = response_service.generate_response(intent=intent, text=payload.text)
    return {
        "intent": intent,
        "confidence": classification.get("confidence", 0.0),
        "response": response_text,
    }


@app.post("/synthesize")
async def synthesize(payload: SynthesisPayload):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text payload must not be empty")
    audio_buffer = tts_service.synthesize(payload.text, rate=payload.rate)
    return StreamingResponse(
        audio_buffer,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=voicebot_response.wav"},
    )


@app.post("/voicebot")
async def voicebot(audio: UploadFile = File(...), rate: Optional[float] = settings.default_tts_rate):
    audio_path = _save_upload_file(audio)
    try:
        transcription = asr_service.transcribe(audio_path)
        classification = intent_service.classify(transcription["text"])
        response_text = response_service.generate_response(
            intent=classification.get("intent", "unknown"), text=transcription["text"]
        )
        audio_buffer = tts_service.synthesize(response_text, rate=rate)

        headers = {
            "X-Transcription": transcription["text"],
            "X-Intent": classification.get("intent", "unknown"),
            "X-Confidence": str(classification.get("confidence", 0.0)),
        }
        return StreamingResponse(
            audio_buffer,
            media_type="audio/wav",
            headers=headers,
        )
    finally:
        os.remove(audio_path)
