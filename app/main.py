"""Motafawweq AI FastAPI Application Entrypoint (v3.0 — NotebookLM-Grade Gemini + Local Fallback)."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.cuda_env import configure_runtime_paths
from app.routers import analysis, health, stt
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

    if settings.active_provider_name == "gemini":
        logger.info(
            "Motafawweq AI v3.0 ready — Active Provider: Google Gemini (model=%s, stt=%s, local_fallback=%s).",
            settings.gemini_model,
            settings.gemini_stt_model,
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
    version="3.0.0",
    description="NotebookLM-Grade Google Gemini Multimodal Engine (Arabic Audio, Vision OCR, Lecture Tutor Explanation & Deep Mind Maps) with Local Offline GPU/CPU Fallback.",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(stt.router)
app.include_router(analysis.router)
