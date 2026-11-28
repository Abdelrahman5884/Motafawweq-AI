"""Health & capability inspection endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.gpu_manager import get_gpu_coordinator
from app.services.gemini_service import get_gemini_client
from app.services.llm_service import get_llm_engine
from app.services.stt_service import get_stt_engine

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    settings = get_settings()
    stt_engine = get_stt_engine()
    llm_engine = get_llm_engine()
    gemini = get_gemini_client()
    coordinator = get_gpu_coordinator()

    return {
        "status": "ok",
        "service": "motafawweq-ai",
        "version": "3.0.0",
        "provider": settings.active_provider_name,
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
            "gemini_multimodal",
        ],
        "gemini": {
            "active": gemini.is_active,
            "configured": gemini.is_configured,
            "model": settings.gemini_model,
            "pro_model": settings.gemini_pro_model,
            "stt_model": settings.gemini_stt_model,
            "use_pro_for_complex": settings.gemini_use_pro_for_complex,
            "allow_local_fallback": settings.gemini_allow_local_fallback,
            "last_used_model": gemini.last_used_model,
            "last_error": gemini.last_error,
        },
        "gpu": {
            "active_owner": coordinator.active_owner,
            "vram": coordinator.vram_snapshot(),
        },
        "stt": {
            "active_provider": settings.active_provider_name,
            "arabic_model": settings.stt_arabic_model,
            "multilingual_model": settings.stt_model,
            "active_engine": "gemini" if gemini.is_active else stt_engine.active_engine,
            "model_loaded": True if gemini.is_active else stt_engine.is_loaded,
            "device": "cloud" if gemini.is_active else stt_engine.device,
            "compute_type": "multimodal" if gemini.is_active else stt_engine.compute_type,
            "gpu_name": stt_engine.gpu_name,
            "multilingual": settings.stt_multilingual,
            "vad_filter": settings.stt_vad_filter,
            "load_error": stt_engine.load_error,
        },
        "llm": {
            "active_provider": settings.active_provider_name,
            "model": f"Gemini ({settings.gemini_model})" if gemini.is_active else settings.llm_model,
            "model_loaded": True if gemini.is_active else llm_engine.is_loaded,
            "device": "cloud" if gemini.is_active else llm_engine.device,
            "quantization": "multimodal-api" if gemini.is_active else llm_engine.quantization,
            "load_error": llm_engine.load_error,
        },
    }
