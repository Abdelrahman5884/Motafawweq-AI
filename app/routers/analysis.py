"""FastAPI router for Lesson AI Analysis (Chapters, NotebookLM Concept Graph, Quiz, Summary)."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.security import verify_internal_secret
from app.schemas.analysis import (
    AnalysisJobCreatedResponse,
    AnalysisJobCreateRequest,
    AnalysisJobStatusResponse,
    AnalysisTaskName,
    ExtractTextResponse,
)
from app.services.document_loader import IMAGE_EXTENSIONS, extract_document_segments
from app.services.llm_service import get_analysis_job_manager

router = APIRouter(
    prefix="/api/v1/analysis",
    tags=["lesson-analysis"],
    dependencies=[Depends(verify_internal_secret)],
)

ALLOWED_DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".pptx", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ALLOWED_TASKS: set[str] = {
    "polish_transcript",
    "explanation",
    "chapters",
    "concept_graph",
    "quiz",
    "summary",
    "student_coach",
}


@router.post(
    "/jobs",
    response_model=AnalysisJobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_analysis_job(
    payload: AnalysisJobCreateRequest,
) -> AnalysisJobCreatedResponse:
    """Enqueue an async AI analysis job from transcript segments, raw text, or student mistakes."""
    has_text_source = bool(payload.segments) or bool(payload.raw_text and payload.raw_text.strip())
    has_mistakes_source = bool(payload.mistakes)
    if not has_text_source and not has_mistakes_source:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Either segments, raw_text, or mistakes must be provided.",
        )

    manager = get_analysis_job_manager()
    job = manager.submit_request(payload)
    return AnalysisJobCreatedResponse(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        progress=job.progress,
        stage=job.stage,
        model=job.model or get_settings().llm_model,
        tasks=job.tasks,
    )


@router.post(
    "/jobs/from-document",
    response_model=AnalysisJobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_document_analysis_job(
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form()] = "",
    subject: Annotated[str, Form()] = "",
    grade: Annotated[str, Form()] = "",
    language: Annotated[str | None, Form()] = None,
    explanation_language: Annotated[str | None, Form()] = None,
    tasks: Annotated[str, Form()] = "chapters,concept_graph,quiz,summary",
    quiz_count: Annotated[int, Form()] = 5,
    settings: Settings = Depends(get_settings),
) -> AnalysisJobCreatedResponse:
    """Upload a PDF/TXT lecture document and enqueue async AI analysis."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, DOCX, PPTX, TXT, MD, and Image (PNG/JPG/WEBP/BMP) files are supported.",
        )

    parsed_tasks: list[AnalysisTaskName] = [
        t.strip()  # type: ignore[misc]
        for t in (tasks or "").split(",")
        if t.strip() in ALLOWED_TASKS
    ]
    if not parsed_tasks:
        parsed_tasks = ["chapters", "concept_graph", "summary"]

    temp_dir = Path(settings.ai_temp_dir)
    await run_in_threadpool(temp_dir.mkdir, parents=True, exist_ok=True)
    temp_path = temp_dir / f"doc_{uuid.uuid4().hex}{suffix}"

    out = None
    try:
        written = 0
        out = await run_in_threadpool(temp_path.open, "wb")
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Document exceeds maximum allowed size ({settings.ai_max_upload_mb} MB).",
                )
            await run_in_threadpool(out.write, chunk)
    except HTTPException:
        if out is not None:
            await run_in_threadpool(out.close)
            out = None
        shutil.rmtree(temp_path, ignore_errors=True)
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if out is not None:
            await run_in_threadpool(out.close)
            out = None
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store uploaded document: {exc}",
        ) from exc
    finally:
        if out is not None:
            await run_in_threadpool(out.close)
        await file.close()

    manager = get_analysis_job_manager()
    job = manager.submit_document(
        temp_path,
        title=title.strip()[:255],
        subject=subject.strip()[:120],
        grade=grade.strip()[:120],
        language=language,
        explanation_language=explanation_language,
        tasks=parsed_tasks,
        quiz_count=max(2, min(12, int(quiz_count))),
    )
    return AnalysisJobCreatedResponse(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        progress=job.progress,
        stage=job.stage,
        model=job.model or settings.llm_model,
        tasks=job.tasks,
    )


@router.post(
    "/extract-text",
    response_model=ExtractTextResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_text_from_file(
    file: Annotated[UploadFile, File(...)],
    label: Annotated[str, Form()] = "",
    settings: Settings = Depends(get_settings),
) -> ExtractTextResponse:
    """Extract clean Arabic/English text segments from an uploaded Image (OCR) or Document (PDF/DOCX/PPTX/TXT)."""
    filename = Path(file.filename or "attachment").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file format for text/OCR extraction.",
        )

    temp_dir = Path(settings.ai_temp_dir)
    await run_in_threadpool(temp_dir.mkdir, parents=True, exist_ok=True)
    temp_path = temp_dir / f"extract_{uuid.uuid4().hex}{suffix}"

    out = None
    try:
        written = 0
        out = await run_in_threadpool(temp_path.open, "wb")
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds maximum allowed size ({settings.ai_max_upload_mb} MB).",
                )
            await run_in_threadpool(out.write, chunk)
        await run_in_threadpool(out.close)
        out = None

        speaker = label.strip()[:120] if label and label.strip() else None
        segments = await run_in_threadpool(extract_document_segments, temp_path, speaker_label=speaker)
        joined_text = "\n\n".join(seg.text for seg in segments if seg.text)
        kind = "image" if suffix in IMAGE_EXTENSIONS else "document"
        return ExtractTextResponse(
            kind=kind,  # type: ignore[arg-type]
            filename=filename,
            char_count=len(joined_text),
            text=joined_text,
            segments=segments,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract text from file: {exc}",
        ) from exc
    finally:
        if out is not None:
            await run_in_threadpool(out.close)
        await file.close()
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


@router.get("/jobs/{job_id}", response_model=AnalysisJobStatusResponse)
def get_analysis_job(job_id: str) -> AnalysisJobStatusResponse:
    job = get_analysis_job_manager().get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis job not found.")
    return job


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis_job(job_id: str) -> None:
    get_analysis_job_manager().delete(job_id)
