"""Motafawweq AI FastAPI Application Entrypoint (v3.1 — Zero-Cost Multi-Provider Cloud Router + Local Fallback)."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.cuda_env import configure_runtime_paths
from app.routers import analysis, assistant, health, stt
from app.services.ai_cache import get_ai_cache
from app.services.cloud_router import get_cloud_router
from app.services.llm_service import get_analysis_job_manager
from app.services.stt_service import get_stt_engine, get_stt_job_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    configure_runtime_paths(hf_home=settings.hf_home, temp_dir=settings.ai_temp_dir)
    engine = get_stt_engine()
    cloud_router = get_cloud_router()
    cache = get_ai_cache()

    if cloud_router.is_active:
        snap = cloud_router.health_snapshot()
        logger.info(
            "Motafawweq AI v3.2 ready — High-Scale Free Cloud Router active: %s (keys=%d, concurrency=%d, cache=%s, local_fallback=%s).",
            snap["configured_providers"],
            snap["total_configured_keys"],
            snap["concurrency"],
            cache.enabled,
            settings.gemini_allow_local_fallback,
        )
    elif settings.stt_preload_on_startup:
        def _warmup() -> None:
            try:
                engine.ensure_loaded()
            except Exception as exc:
                logger.error("Background STT model warmup failed: %s", exc)

        threading.Thread(target=_warmup, name="stt-model-warmup", daemon=True).start()

    yield

    get_stt_job_manager().shutdown()
    get_analysis_job_manager().shutdown()


app = FastAPI(
    title="Motafawweq AI Service",
    version="3.2.0",
    description="High-Scale Zero-Cost Multi-Provider Open-Source Cloud AI Router (Gemini + Groq + OpenRouter + Cerebras + NVIDIA NIM) with Multi-Key Rotation, SHA-256 Deduplication Cache & Local Offline GPU/CPU Fallback.",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(stt.router)
app.include_router(analysis.router)
app.include_router(assistant.router)
