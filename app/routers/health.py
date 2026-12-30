"""Health & capability inspection endpoint."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Header

from app.core.config import get_settings
from app.core.gpu_manager import get_gpu_coordinator
from app.services.ai_cache import get_ai_cache
from app.services.cloud_router import get_cloud_router
from app.services.gemini_service import get_gemini_client
from app.services.llm_service import get_llm_engine
from app.services.stt_service import get_stt_engine

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(
    x_ai_internal_secret: str | None = Header(default=None, alias="X-AI-Internal-Secret"),
) -> dict:
    settings = get_settings()
    expected = (settings.ai_internal_secret or "").strip()
    is_authenticated = bool(
        expected and x_ai_internal_secret and hmac.compare_digest(x_ai_internal_secret, expected)
    )

    if not is_authenticated:
        return {
            "status": "ok",
            "service": "motafawweq-ai",
            "version": "3.2.0",
        }
    stt_engine = get_stt_engine()
    llm_engine = get_llm_engine()
    gemini = get_gemini_client()
    cloud_router = get_cloud_router()
    ai_cache = get_ai_cache()
    coordinator = get_gpu_coordinator()

    router_snap = cloud_router.health_snapshot()
    cloud_active = cloud_router.is_active
    configured_cloud = router_snap["configured_providers"]
    stt_cloud_active = cloud_active and any(p in ("gemini", "groq") for p in configured_cloud)
    primary_cloud = configured_cloud[0] if configured_cloud else None

    primary_model_map = {
        "gemini": (f"Gemini ({settings.gemini_model})", "gemini"),
        "groq": (f"Groq ({settings.groq_model})", "groq_whisper"),
        "openrouter": (f"OpenRouter ({settings.openrouter_model})", stt_engine.active_engine),
        "cerebras": (f"Cerebras ({settings.cerebras_model})", stt_engine.active_engine),
        "nvidia": (f"NVIDIA NIM ({settings.nvidia_model})", stt_engine.active_engine),
    }
    primary_llm_label, primary_stt_engine = primary_model_map.get(
        primary_cloud or "",
        (settings.llm_model, stt_engine.active_engine),
    )

    return {
        "status": "ok",
        "service": "motafawweq-ai",
        "version": "3.2.0",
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
            "free_cloud_router",
            "groq_open_source",
            "openrouter_free",
            "cerebras_open_source",
            "nvidia_nim",
            "multi_key_pool",
            "content_hash_cache",
            "multi_task_prompt_fusion",
            "voice_assistant",
            "neural_tts",
        ],
        "cache": ai_cache.stats(),
        "cloud_router": router_snap,
        "gemini": {
            "active": gemini.is_active,
            "configured": gemini.is_configured,
            "keys_count": len(gemini.key_pool),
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
            "active_provider": settings.active_provider_name if stt_cloud_active else "local",
            "arabic_model": settings.stt_arabic_model,
            "multilingual_model": settings.stt_model,
            "active_engine": primary_stt_engine if stt_cloud_active else stt_engine.active_engine,
            "model_loaded": True if stt_cloud_active else stt_engine.is_loaded,
            "device": "cloud" if stt_cloud_active else stt_engine.device,
            "compute_type": "cloud-api" if stt_cloud_active else stt_engine.compute_type,
            "gpu_name": stt_engine.gpu_name,
            "multilingual": settings.stt_multilingual,
            "vad_filter": settings.stt_vad_filter,
            "load_error": stt_engine.load_error,
        },
        "llm": {
            "active_provider": settings.active_provider_name,
            "model": router_snap["last_used_model"] or primary_llm_label,
            "model_loaded": True if cloud_active else llm_engine.is_loaded,
            "device": "cloud" if cloud_active else llm_engine.device,
            "quantization": "free-cloud-router" if cloud_active else llm_engine.quantization,
            "load_error": llm_engine.load_error,
        },
    }
