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

    # ─── Cloud-First Provider Selection (NotebookLM-Grade Google Gemini + Local Offline Fallback) ───
    # "auto": uses Google Gemini whenever GEMINI_API_KEY is set, else local GPU/CPU engines
    # "gemini": strictly uses Google Gemini (fails clearly if GEMINI_API_KEY is missing)
    # "local": strictly uses local GPU/CPU models (QwenCleo-ASR + Whisper + Qwen2.5-3B + EasyOCR)
    ai_provider: Literal["auto", "gemini", "local"] = Field(default="auto", alias="AI_PROVIDER")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_pro_model: str = Field(default="gemini-2.5-pro", alias="GEMINI_PRO_MODEL")
    gemini_stt_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_STT_MODEL")
    gemini_fallback_models: str = Field(
        default="gemini-2.5-flash,gemini-2.5-pro,gemini-2.0-flash",
        alias="GEMINI_FALLBACK_MODELS",
    )
    gemini_use_pro_for_complex: bool = Field(default=False, alias="GEMINI_USE_PRO_FOR_COMPLEX")
    gemini_allow_local_fallback: bool = Field(default=True, alias="GEMINI_ALLOW_LOCAL_FALLBACK")
    gemini_max_input_chars: int = Field(default=180000, alias="GEMINI_MAX_INPUT_CHARS")
    gemini_max_output_tokens: int = Field(default=8192, alias="GEMINI_MAX_OUTPUT_TOKENS")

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
    def use_gemini(self) -> bool:
        if self.ai_provider == "local":
            return False
        if self.ai_provider == "gemini":
            return True
        return self.has_gemini_key

    @property
    def active_provider_name(self) -> Literal["gemini", "local"]:
        return "gemini" if (self.use_gemini and self.has_gemini_key) else "local"

    @property
    def gemini_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.gemini_fallback_models or "").split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
