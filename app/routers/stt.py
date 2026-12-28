"""Speech-to-Text REST API endpoints (async job queue + sync helper)."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.security import verify_internal_secret
from app.schemas.stt import SttJobStatusResponse, TranscribeResult, UrlTranscribeRequest
from app.services.media_loader import sanitize_extension, validate_embed_url
from app.services.stt_service import get_stt_engine, get_stt_job_manager

router = APIRouter(
    prefix="/api/v1/stt",
    tags=["speech-to-text"],
    dependencies=[Depends(verify_internal_secret)],
)

CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks


async def _persist_upload_to_temp(upload: UploadFile, settings: Settings) -> Path:
    temp_dir = Path(settings.ai_temp_dir)
    await run_in_threadpool(temp_dir.mkdir, parents=True, exist_ok=True)
    ext = sanitize_extension(upload.filename)
    target = temp_dir / f"stt_{uuid.uuid4().hex}{ext}"

    written = 0
    out = None
    try:
        out = await run_in_threadpool(target.open, "wb")
        while True:
            chunk = await upload.read(CHUNK_SIZE)
            if not chunk:
                break
            written += len(chunk)
            if written > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Media file exceeds maximum allowed size ({settings.ai_max_upload_mb} MB).",
                )
            await run_in_threadpool(out.write, chunk)
    except HTTPException:
        if out is not None:
            await run_in_threadpool(out.close)
            out = None
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if out is not None:
            await run_in_threadpool(out.close)
            out = None
        target.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read uploaded media file.",
        ) from exc
    finally:
        if out is not None:
            await run_in_threadpool(out.close)
        await upload.close()

    if written == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded media file is empty.",
        )

    return target


@router.post(
    "/jobs",
    response_model=SttJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_file_transcription_job(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    speaker: str | None = Form(default=None),
    context: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
) -> SttJobStatusResponse:
    temp_path = await _persist_upload_to_temp(file, settings)
    manager = get_stt_job_manager()
    return manager.submit_file_job(
        temp_path,
        language=language,
        speaker=(speaker or "المعلم").strip() or "المعلم",
        context=(context or "").strip()[:400] or None,
    )


@router.post(
    "/jobs/from-url",
    response_model=SttJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_url_transcription_job(
    payload: UrlTranscribeRequest,
) -> SttJobStatusResponse:
    try:
        safe_url = validate_embed_url(payload.url)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    manager = get_stt_job_manager()
    return manager.submit_url_job(
        safe_url,
        language=payload.language,
        speaker=(payload.speaker or "المعلم").strip() or "المعلم",
        context=(payload.context or "").strip()[:400] or None,
    )


@router.get("/jobs/{job_id}", response_model=SttJobStatusResponse)
def get_transcription_job_status(job_id: str) -> SttJobStatusResponse:
    job = get_stt_job_manager().get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Transcription job not found or expired.",
        )
    return job


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_transcription_job(job_id: str) -> None:
    get_stt_job_manager().delete_job(job_id)


@router.post("/transcribe", response_model=TranscribeResult)
async def transcribe_sync(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    speaker: str | None = Form(default=None),
    context: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
) -> TranscribeResult:
    """Synchronous transcription endpoint for short clips and direct diagnostics."""
    temp_path = await _persist_upload_to_temp(file, settings)
    try:
        return await run_in_threadpool(
            get_stt_engine().transcribe_file,
            temp_path,
            language=language,
            speaker=(speaker or "المعلم").strip() or "المعلم",
            context=(context or "").strip()[:400] or None,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc) or "فشل تفريغ الصوت. يرجى إعادة المحاولة.",
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)
