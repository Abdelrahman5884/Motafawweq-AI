"""Unit tests for Motafawweq Voice & Action AI Assistant endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.services.assistant_service import clean_text_for_speech, resolve_tts_voice


def _headers() -> dict[str, str]:
    settings = get_settings()
    return {"X-AI-Internal-Secret": settings.ai_internal_secret or "motafawweq-local-ai-secret-change-in-prod"}


def test_clean_text_for_speech_strips_markdown_and_emojis():
    raw = "✅ **تم إنشاء مقرر الفيزياء** بنجاح! راجع الرابط https://motafawweq.edu/courses — `ممتاز`"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "✅" not in cleaned
    assert "تم إنشاء مقرر الفيزياء" in cleaned


def test_resolve_tts_voice_matches_script_and_gender():
    assert resolve_tts_voice("أهلاً بك يا مستر", language="ar", voice_gender="female") == "ar-EG-SalmaNeural"
    assert resolve_tts_voice("أهلاً بك يا مستر", language="ar", voice_gender="male") == "ar-EG-ShakirNeural"
    assert resolve_tts_voice("Hello teacher, course created", language="en", voice_gender="female") == "en-US-AriaNeural"
    assert resolve_tts_voice("Hello teacher, course created", language="en", voice_gender="male") == "en-US-GuyNeural"


def test_assistant_plan_instant_confirmation_and_cancellation():
    client = TestClient(app)
    payload = {
        "message": "أيوه نفذ",
        "language": "ar",
        "pending_confirmation": {
            "token": "tok-123",
            "tool": "teacher_delete_course",
            "summary_ar": "حذف مقرر الفيزياء",
        },
        "tools": [],
    }
    resp = client.post("/api/v1/assistant/plan", json=payload, headers=_headers())
    assert resp.status_code == 200
    data = resp.json()
    assert data["confirmation_decision"] == "confirm"
    assert data["actions"] == []

    payload["message"] = "لأ الغي"
    resp2 = client.post("/api/v1/assistant/plan", json=payload, headers=_headers())
    assert resp2.status_code == 200
    assert resp2.json()["confirmation_decision"] == "cancel"


def test_assistant_plan_filters_unauthorized_tools(monkeypatch):
    from app.services import assistant_service

    class _FakeRouter:
        is_active = True

        def generate_json(self, system_prompt, user_prompt, **kwargs):
            return (
                {
                    "reply": "جاري إنشاء مقرر الفيزياء",
                    "spoken_reply": "حاضر، بنشئلك مقرر الفيزياء حالاً.",
                    "confirmation_decision": "none",
                    "actions": [
                        {"tool": "teacher_create_course", "arguments": {"title_ar": "الفيزياء", "subject_ar": "الفيزياء"}},
                        {"tool": "admin_delete_everything", "arguments": {}},
                    ],
                    "suggestions": ["افتح صفحة المقررات"],
                },
                "Gemini (gemini-2.5-flash)",
                "gemini",
            )

    monkeypatch.setattr(assistant_service, "get_cloud_router", lambda: _FakeRouter())

    client = TestClient(app)
    resp = client.post(
        "/api/v1/assistant/plan",
        json={
            "message": "اعملي مقرر فيزياء",
            "language": "ar",
            "tools": [
                {
                    "name": "teacher_create_course",
                    "description": "Create a course",
                    "parameters": {"title_ar": "string"},
                }
            ],
        },
        headers=_headers(),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["actions"]) == 1
    assert data["actions"][0]["tool"] == "teacher_create_course"
    assert data["model"] == "Gemini (gemini-2.5-flash)"


def test_assistant_speak_streams_audio(monkeypatch):
    from app.routers import assistant as assistant_router

    async def _fake_tts(**kwargs):
        return b"FAKE_MP3_BYTES", "ar-EG-SalmaNeural"

    monkeypatch.setattr(assistant_router, "synthesize_speech_bytes", _fake_tts)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/assistant/speak",
        json={"text": "أهلاً بك في منصة متفوّق", "language": "ar", "voice_gender": "female"},
        headers=_headers(),
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/mpeg")
    assert resp.headers["x-assistant-voice"] == "ar-EG-SalmaNeural"
    assert resp.content == b"FAKE_MP3_BYTES"


def test_assistant_live_token_endpoint_returns_ephemeral_token(monkeypatch):
    from app.routers import assistant as assistant_router

    def _fake_live_token():
        return {
            "token": "auth_tokens/unit-test-token",
            "ws_url": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContentConstrained",
            "model": "models/gemini-3.1-flash-live-preview",
            "fallback_model": "models/gemini-2.5-flash-native-audio-latest",
            "expires_in_seconds": 1800,
        }

    monkeypatch.setattr(assistant_router, "create_gemini_live_ephemeral_token", _fake_live_token)

    client = TestClient(app)
    resp = client.post("/api/v1/assistant/live-token", headers=_headers())
    assert resp.status_code == 200
    data = resp.json()
    assert data["token"] == "auth_tokens/unit-test-token"
    assert data["model"] == "models/gemini-3.1-flash-live-preview"
    assert data["fallback_model"] == "models/gemini-2.5-flash-native-audio-latest"
    assert data["expires_in_seconds"] == 1800
