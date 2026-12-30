"""Pydantic schemas for the Motafawweq Voice & Action AI Assistant endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class AssistantHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class AssistantToolDefinition(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(..., min_length=1, max_length=500)
    parameters: dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False

    @field_validator("parameters", mode="before")
    @classmethod
    def _coerce_empty_list_to_dict(cls, v: Any) -> Any:
        if v is None or (isinstance(v, list) and len(v) == 0):
            return {}
        return v


class AssistantPendingConfirmation(BaseModel):
    token: str = Field(..., min_length=1, max_length=120)
    tool: str = Field(..., min_length=1, max_length=80)
    summary_ar: str = Field(default="", max_length=500)
    summary_en: str = Field(default="", max_length=500)


class AssistantPlanRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    language: Literal["ar", "en"] = "ar"
    history: list[AssistantHistoryItem] = Field(default_factory=list, max_length=16)
    user_context: dict[str, Any] = Field(default_factory=dict)
    tools: list[AssistantToolDefinition] = Field(default_factory=list, max_length=50)
    pending_confirmation: AssistantPendingConfirmation | None = None

    @field_validator("user_context", mode="before")
    @classmethod
    def _coerce_ctx_list_to_dict(cls, v: Any) -> Any:
        if v is None or (isinstance(v, list) and len(v) == 0):
            return {}
        return v


class AssistantPlannedAction(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AssistantPlanResponse(BaseModel):
    reply: str
    spoken_reply: str
    actions: list[AssistantPlannedAction] = Field(default_factory=list)
    confirmation_decision: Literal["none", "confirm", "cancel"] = "none"
    suggestions: list[str] = Field(default_factory=list)
    model: str = "unknown"
    provider: str = "unknown"


class AssistantSpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    language: Literal["ar", "en"] = "ar"
    voice_gender: Literal["female", "male"] = "female"
    voice: str | None = Field(default=None, max_length=80)
    rate: str = Field(default="+4%", max_length=16)


class AssistantTranscribeResponse(BaseModel):
    text: str
    language: str = "ar"
    model: str = "unknown"
    duration_seconds: int = 0
    processing_seconds: float = 0.0


class AssistantLiveTokenResponse(BaseModel):
    token: str
    ws_url: str
    model: str
    fallback_model: str
    expires_in_seconds: int = 1800

