"""Request & response schemas for Speech-to-Text endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TranscriptSegment(BaseModel):
    start_seconds: int = Field(ge=0)
    end_seconds: int = Field(ge=0)
    start_exact: float = Field(ge=0.0)
    end_exact: float = Field(ge=0.0)
    timestamp: str
    speaker: str = "المعلم"
    text: str
    language: str | None = None


class TranscribeResult(BaseModel):
    model: str
    device: str
    compute_type: str
    detected_language: str
    detected_language_name_ar: str
    detected_language_name_en: str
    language_probability: float
    duration_seconds: int
    processing_seconds: float
    full_text: str
    segments: list[TranscriptSegment]


class SttJobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    stage: str
    model: str | None = None
    detected_language: str | None = None
    detected_language_name_ar: str | None = None
    detected_language_name_en: str | None = None
    language_probability: float | None = None
    duration_seconds: int | None = None
    segments_processed: int = 0
    error: str | None = None
    result: TranscribeResult | None = None


class UrlTranscribeRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    language: str | None = Field(default=None, max_length=16)
    speaker: str | None = Field(default=None, max_length=120)
    context: str | None = Field(default=None, max_length=400)

    @field_validator("language")
    @classmethod
    def normalize_language(cls, value: str | None) -> str | None:
        if not value:
            return None
        cleaned = value.strip().lower()
        if cleaned in ("", "auto", "detect", "any"):
            return None
        return cleaned
