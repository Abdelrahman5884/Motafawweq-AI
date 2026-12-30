"""Voice & Action AI Assistant REST API endpoints (Plan + Fast STT + Neural Egyptian TTS)."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.security import verify_internal_secret
from app.schemas.assistant import (
    AssistantLiveTokenResponse,
    AssistantPlanRequest,
    AssistantPlanResponse,
    AssistantSpeakRequest,
    AssistantTranscribeResponse,
)
from app.services.assistant_service import (
    create_gemini_live_ephemeral_token,
    plan_assistant_turn,
    synthesize_speech_bytes,
    transcribe_voice_command,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/assistant",
    tags=["voice-assistant"],
    dependencies=[Depends(verify_internal_secret)],
)

ALLOWED_AUDIO_EXTS = {".webm", ".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a", ".mp4", ".aac", ".flac"}
MAX_VOICE_COMMAND_BYTES = 15 * 1024 * 1024  # 15 MB cap for interactive voice commands


def _safe_audio_ext(filename: str | None) -> str:
    ext = Path(filename or "voice.webm").suffix.lower()
    return ext if ext in ALLOWED_AUDIO_EXTS else ".webm"


@router.post("/plan", response_model=AssistantPlanResponse)
async def assistant_plan(payload: AssistantPlanRequest) -> AssistantPlanResponse:
    """Plan the assistant's conversational response and platform tool calls."""
    return await run_in_threadpool(plan_assistant_turn, payload)


@router.post("/transcribe", response_model=AssistantTranscribeResponse)
async def assistant_transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(default="ar"),
    settings: Settings = Depends(get_settings),
) -> AssistantTranscribeResponse:
    """Fast synchronous Speech-to-Text for browser microphone voice commands."""
    temp_dir = Path(settings.ai_temp_dir)
    await run_in_threadpool(temp_dir.mkdir, parents=True, exist_ok=True)
    ext = _safe_audio_ext(file.filename)
    temp_path = temp_dir / f"voice_cmd_{uuid.uuid4().hex}{ext}"

    written = 0
    try:
        content = await file.read(MAX_VOICE_COMMAND_BYTES + 1)
        written = len(content)
        if written == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Uploaded voice audio is empty.",
            )
        if written > MAX_VOICE_COMMAND_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Voice clip exceeds maximum allowed size (15 MB).",
            )
        await run_in_threadpool(temp_path.write_bytes, content)
    finally:
        await file.close()

    try:
        return await run_in_threadpool(transcribe_voice_command, temp_path, language)
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "no clear speech" in low or "no speech" in low or "empty" in low:
            logger.info("Voice command contained no clear speech: %s", msg)
            return AssistantTranscribeResponse(
                text="",
                language=(language or "ar"),
                model="no-speech",
                duration_seconds=0,
                processing_seconds=0.0,
            )
        logger.warning("Voice command transcription failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=msg or "Could not transcribe voice audio.",
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/speak")
async def assistant_speak(payload: AssistantSpeakRequest) -> Response:
    """Synthesize natural Egyptian Arabic / English neural speech as audio/mpeg."""
    try:
        audio_bytes, voice_used = await synthesize_speech_bytes(
            text=payload.text,
            language=payload.language,
            voice_gender=payload.voice_gender,
            voice=payload.voice,
            rate=payload.rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Neural TTS synthesis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Neural TTS temporarily unavailable: {exc}",
        ) from exc

    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "X-Assistant-Voice": voice_used,
            "Cache-Control": "private, max-age=1800",
        },
    )


@router.post("/live-token", response_model=AssistantLiveTokenResponse)
async def assistant_live_token() -> AssistantLiveTokenResponse:
    """Mint a single-use short-lived Gemini Live ephemeral token for direct browser WebSocket audio."""
    try:
        data = await run_in_threadpool(create_gemini_live_ephemeral_token)
        return AssistantLiveTokenResponse(**data)
    except Exception as exc:
        logger.warning("Gemini Live token creation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc) or "Could not initialize Gemini Live session.",
        ) from exc
