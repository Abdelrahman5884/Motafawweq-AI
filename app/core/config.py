"""Typed application settings loaded from environment / .env."""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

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

    # Speech-to-Text Dual-Engine Settings
    # Arabic / Egyptian Dialect + Arabic<->English code-switching engine
    stt_arabic_model: str = Field(default="mohammedaly22/QwenCleo-ASR", alias="STT_ARABIC_MODEL")
    # Multilingual engine for pure English, French, German, Spanish & 99+ non-Arabic languages
    stt_model: str = Field(default="large-v3", alias="STT_MODEL")
    # Lightweight CPU-only language detector (0 MB VRAM, ~0.25s)
    stt_lang_detect_model: str = Field(default="small", alias="STT_LANG_DETECT_MODEL")
    stt_device: str = Field(default="auto", alias="STT_DEVICE")
    stt_compute_type: str = Field(default="int8_float16", alias="STT_COMPUTE_TYPE")
    stt_beam_size: int = Field(default=5, alias="STT_BEAM_SIZE")
    stt_vad_filter: bool = Field(default=True, alias="STT_VAD_FILTER")
    stt_multilingual: bool = Field(default=True, alias="STT_MULTILINGUAL")
    stt_preload_on_startup: bool = Field(default=True, alias="STT_PRELOAD_ON_STARTUP")
    stt_cpu_threads: int = Field(default=6, alias="STT_CPU_THREADS")

    # Local Bilingual Structured-JSON LLM (Arabic Proofreading, Lecture Explanation, Chapters, Mind Map, Quiz & Coach)
    llm_model: str = Field(default="unsloth/Qwen3-4B-Instruct-2507-bnb-4bit", alias="LLM_MODEL")
    llm_fallback_model: str = Field(default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit", alias="LLM_FALLBACK_MODEL")
    llm_device: str = Field(default="auto", alias="LLM_DEVICE")
    llm_quantization: str = Field(default="4bit", alias="LLM_QUANTIZATION")
    llm_max_input_chars: int = Field(default=22000, alias="LLM_MAX_INPUT_CHARS")
    llm_max_new_tokens: int = Field(default=3584, alias="LLM_MAX_NEW_TOKENS")
    llm_default_quiz_count: int = Field(default=5, alias="LLM_DEFAULT_QUIZ_COUNT")

    # Resource safety limits
    ai_max_upload_mb: int = Field(default=100, alias="AI_MAX_UPLOAD_MB")
    ai_job_ttl_seconds: int = Field(default=1800, alias="AI_JOB_TTL_SECONDS")
    ai_url_download_timeout: int = Field(default=180, alias="AI_URL_DOWNLOAD_TIMEOUT")

    # Cache & temporary working storage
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
