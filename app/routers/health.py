"""Health & capability inspection endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.gpu_manager import get_gpu_coordinator
from app.services.llm_service import get_llm_engine
from app.services.stt_service import get_stt_engine

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    settings = get_settings()
    stt_engine = get_stt_engine()
    llm_engine = get_llm_engine()
    coordinator = get_gpu_coordinator()

    return {
        "status": "ok",
        "service": "motafawweq-ai",
        "version": "2.1.0",
        "capabilities": [
            "speech_to_text",
            "arabic_proofreading",
            "lecture_explanation",
            "chapter_indexing",
            "concept_graph",
            "quiz_generation",
            "summary",
            "student_coach",
            "image_ocr",
        ],
        "gpu": {
            "active_owner": coordinator.active_owner,
            "vram": coordinator.vram_snapshot(),
        },
        "stt": {
            "arabic_model": settings.stt_arabic_model,
            "multilingual_model": settings.stt_model,
            "active_engine": stt_engine.active_engine,
            "model_loaded": stt_engine.is_loaded,
            "device": stt_engine.device,
            "compute_type": stt_engine.compute_type,
            "gpu_name": stt_engine.gpu_name,
            "multilingual": settings.stt_multilingual,
            "vad_filter": settings.stt_vad_filter,
            "load_error": stt_engine.load_error,
        },
        "llm": {
            "model": settings.llm_model,
            "model_loaded": llm_engine.is_loaded,
            "device": llm_engine.device,
            "quantization": llm_engine.quantization,
            "load_error": llm_engine.load_error,
        },
    }
