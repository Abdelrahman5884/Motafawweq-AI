"""Typed application settings loaded from environment / .env."""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_runtime_subdir(subdir: str, fallback: str) -> str:
    d_runtime = Path("D:/Motafawweq-ai-runtime") / subdir
    if d_runtime.parent.exists():
        d_runtime.mkdir(parents=True, exist_ok=True)
        return str(d_runtime)
    return fallback


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ai_host: str = Field(default="127.0.0.1", alias="AI_HOST")
    ai_port: int = Field(default=8001, alias="AI_PORT")
    ai_internal_secret: str = Field(
        default="motafawweq-local-ai-secret-change-in-prod",
        alias="AI_INTERNAL_SECRET",
    )

    # ─── Cloud-First Free Multi-Provider Router (Gemini Free + Groq Open-Source Free + OpenRouter Free) ───
    # "auto": routes across all configured free cloud providers (CLOUD_PROVIDER_ORDER), then local GPU/CPU fallback
    # "cloud": strictly use configured cloud providers (fails clearly if none configured)
    # "gemini" / "groq" / "openrouter": pin a single cloud provider
    # "local": strictly use local GPU/CPU models offline (QwenCleo-ASR + Whisper + Qwen2.5-3B + EasyOCR)
    ai_provider: Literal["auto", "cloud", "gemini", "groq", "openrouter", "local"] = Field(
        default="auto", alias="AI_PROVIDER"
    )
    cloud_provider_order: str = Field(
        default="gemini,groq,openrouter",
        alias="CLOUD_PROVIDER_ORDER",
    )

    # 1. Google Gemini Free Tier (+ Google AI Studio hosted Open-Source Gemma 4 31B fallback)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_pro_model: str = Field(default="gemini-2.5-pro", alias="GEMINI_PRO_MODEL")
    gemini_stt_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_STT_MODEL")
    gemini_fallback_models: str = Field(
        default="gemini-2.5-flash,gemini-3.8-flash,gemini-2.5-flash-lite,gemma-4-31b-it",
        alias="GEMINI_FALLBACK_MODELS",
    )
    gemini_use_pro_for_complex: bool = Field(default=False, alias="GEMINI_USE_PRO_FOR_COMPLEX")
    gemini_allow_local_fallback: bool = Field(default=True, alias="GEMINI_ALLOW_LOCAL_FALLBACK")
    gemini_max_input_chars: int = Field(default=180000, alias="GEMINI_MAX_INPUT_CHARS")
    gemini_max_output_tokens: int = Field(default=8192, alias="GEMINI_MAX_OUTPUT_TOKENS")

    # 2. Groq Free Tier (Open-Source Llama 3.3 70B / Qwen3 Multimodal / Whisper-v3-Turbo LPU — $0, no card)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    groq_vision_model: str = Field(default="qwen/qwen3.8-27b", alias="GROQ_VISION_MODEL")
    groq_stt_model: str = Field(default="whisper-large-v3-turbo", alias="GROQ_STT_MODEL")
    groq_fallback_models: str = Field(
        default="llama-3.3-70b-versatile,qwen/qwen3.8-27b,llama-3.1-8b-instant",
        alias="GROQ_FALLBACK_MODELS",
    )
    groq_vision_fallback_models: str = Field(
        default="qwen/qwen3.8-27b,meta-llama/llama-4-scout-17b-16e-instruct",
        alias="GROQ_VISION_FALLBACK_MODELS",
    )

    # 3. OpenRouter Free Tier (20+ Open-Source :free Models — auto-routed via openrouter/free — $0, no card)
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")
    openrouter_model: str = Field(default="openrouter/free", alias="OPENROUTER_MODEL")
    openrouter_vision_model: str = Field(default="openrouter/free", alias="OPENROUTER_VISION_MODEL")
    openrouter_fallback_models: str = Field(
        default="openrouter/free,google/gemma-3-27b-it:free,meta-llama/llama-3.3-70b-instruct:free",
        alias="OPENROUTER_FALLBACK_MODELS",
    )
    openrouter_vision_fallback_models: str = Field(
        default="openrouter/free,google/gemma-3-27b-it:free",
        alias="OPENROUTER_VISION_FALLBACK_MODELS",
    )

    # ─── Local Offline Fallback: Speech-to-Text Dual-Engine Settings ───
    stt_arabic_model: str = Field(default="mohammedaly22/QwenCleo-ASR", alias="STT_ARABIC_MODEL")
    stt_model: str = Field(default="large-v3", alias="STT_MODEL")
    stt_lang_detect_model: str = Field(default="small", alias="STT_LANG_DETECT_MODEL")
    stt_device: str = Field(default="auto", alias="STT_DEVICE")
    stt_compute_type: str = Field(default="int8_float16", alias="STT_COMPUTE_TYPE")
    stt_beam_size: int = Field(default=5, alias="STT_BEAM_SIZE")
    stt_vad_filter: bool = Field(default=True, alias="STT_VAD_FILTER")
    stt_multilingual: bool = Field(default=True, alias="STT_MULTILINGUAL")
    stt_preload_on_startup: bool = Field(default=True, alias="STT_PRELOAD_ON_STARTUP")
    stt_cpu_threads: int = Field(default=6, alias="STT_CPU_THREADS")

    # ─── Local Offline Fallback: Local Bilingual Structured-JSON LLM ───
    llm_model: str = Field(default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit", alias="LLM_MODEL")
    llm_fallback_model: str = Field(default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit", alias="LLM_FALLBACK_MODEL")
    llm_device: str = Field(default="auto", alias="LLM_DEVICE")
    llm_quantization: str = Field(default="4bit", alias="LLM_QUANTIZATION")
    llm_max_input_chars: int = Field(default=18000, alias="LLM_MAX_INPUT_CHARS")
    llm_max_new_tokens: int = Field(default=3584, alias="LLM_MAX_NEW_TOKENS")
    llm_default_quiz_count: int = Field(default=5, alias="LLM_DEFAULT_QUIZ_COUNT")

    # ─── Resource Safety Limits ───
    ai_max_upload_mb: int = Field(default=100, alias="AI_MAX_UPLOAD_MB")
    ai_job_ttl_seconds: int = Field(default=1800, alias="AI_JOB_TTL_SECONDS")
    ai_url_download_timeout: int = Field(default=180, alias="AI_URL_DOWNLOAD_TIMEOUT")

    # ─── Cache & Temporary Working Storage ───
    hf_home: str = Field(
        default_factory=lambda: _default_runtime_subdir(
            "hf-cache", str(Path.home() / ".cache" / "huggingface")
        ),
        alias="HF_HOME",
    )
    ai_temp_dir: str = Field(
        default_factory=lambda: _default_runtime_subdir(
            "temp", str(Path(tempfile.gettempdir()) / "motafawweq-ai")
        ),
        alias="AI_TEMP_DIR",
    )
    ocr_model_dir: str = Field(
        default_factory=lambda: _default_runtime_subdir(
            "ocr-models", str(Path.home() / ".cache" / "motafawweq-ocr")
        ),
        alias="OCR_MODEL_DIR",
    )

    @property
    def max_upload_bytes(self) -> int:
        return max(1, self.ai_max_upload_mb) * 1024 * 1024

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key.strip())

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.openrouter_api_key and self.openrouter_api_key.strip())

    @property
    def has_any_cloud_key(self) -> bool:
        return self.has_gemini_key or self.has_groq_key or self.has_openrouter_key

    @property
    def use_gemini(self) -> bool:
        if self.ai_provider in ("local", "groq", "openrouter"):
            return False
        if self.ai_provider == "gemini":
            return True
        return self.has_gemini_key

    @property
    def use_cloud(self) -> bool:
        if self.ai_provider == "local":
            return False
        if self.ai_provider in ("cloud", "gemini", "groq", "openrouter"):
            return True
        return self.has_any_cloud_key

    @property
    def cloud_provider_list(self) -> list[str]:
        if self.ai_provider in ("gemini", "groq", "openrouter"):
            return [self.ai_provider]
        allowed = ("gemini", "groq", "openrouter")
        parsed = [
            p.strip().lower()
            for p in (self.cloud_provider_order or "").split(",")
            if p.strip().lower() in allowed
        ]
        return list(dict.fromkeys(parsed or list(allowed)))

    @property
    def configured_cloud_providers(self) -> list[str]:
        flags = {
            "gemini": self.has_gemini_key,
            "groq": self.has_groq_key,
            "openrouter": self.has_openrouter_key,
        }
        return [p for p in self.cloud_provider_list if flags.get(p, False)]

    @property
    def active_provider_name(self) -> Literal["cloud_router", "gemini", "groq", "openrouter", "local"]:
        if not self.use_cloud:
            return "local"
        configured = self.configured_cloud_providers
        if not configured:
            return "local"
        if len(configured) == 1:
            return configured[0]  # type: ignore[return-value]
        return "cloud_router"

    @property
    def gemini_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.gemini_fallback_models or "").split(",") if m.strip()]

    @property
    def groq_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.groq_fallback_models or "").split(",") if m.strip()]

    @property
    def groq_vision_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.groq_vision_fallback_models or "").split(",") if m.strip()]

    @property
    def openrouter_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.openrouter_fallback_models or "").split(",") if m.strip()]

    @property
    def openrouter_vision_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.openrouter_vision_fallback_models or "").split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
