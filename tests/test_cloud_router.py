"""Unit tests for the Zero-Cost Multi-Provider Open-Source Cloud AI Router (Gemini + Groq + OpenRouter)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.services.cloud_router import (
    CloudAiRouter,
    GroqOpenSourceClient,
    OpenRouterFreeClient,
)
from app.services.gemini_service import GeminiMultimodalClient


def test_cloud_router_auto_fails_over_gemini_429_to_groq_then_openrouter() -> None:
    s = Settings(
        AI_PROVIDER="auto",
        CLOUD_PROVIDER_ORDER="gemini,groq,openrouter",
        GEMINI_API_KEY="fake-gem",
        GROQ_API_KEY="fake-groq",
        OPENROUTER_API_KEY="fake-or",
    )
    gemini = GeminiMultimodalClient(s)
    groq = GroqOpenSourceClient(s)
    openrouter = OpenRouterFreeClient(s)

    calls: list[str] = []

    def fail_gemini(*args, **kwargs):
        calls.append("gemini")
        raise RuntimeError("429 RESOURCE_EXHAUSTED: requests per minute limit exceeded")

    def fail_groq(*args, **kwargs):
        calls.append("groq")
        raise RuntimeError("429 rate_limit_exceeded: tokens per day limit")

    def ok_openrouter(*args, **kwargs):
        calls.append("openrouter")
        return {"labelAr": "التحليل الكيميائي", "children": []}, "google/gemma-3-27b-it:free"

    gemini.generate_json = fail_gemini  # type: ignore[method-assign]
    groq.generate_json = fail_groq  # type: ignore[method-assign]
    openrouter.generate_json = ok_openrouter  # type: ignore[method-assign]

    router = CloudAiRouter(s, gemini=gemini, groq=groq, openrouter=openrouter)
    parsed, model_label, provider = router.generate_json("sys", "usr")

    assert provider == "openrouter"
    assert model_label == "OpenRouter (google/gemma-3-27b-it:free)"
    assert parsed == {"labelAr": "التحليل الكيميائي", "children": []}
    assert calls == ["gemini", "groq", "openrouter"]

    # Both Gemini & Groq should now be in cooldown, so the next call goes straight to OpenRouter first!
    snap = router.health_snapshot()
    assert snap["providers"]["gemini"]["cooldown_remaining_sec"] > 0
    assert snap["providers"]["groq"]["cooldown_remaining_sec"] > 0
    assert snap["providers"]["openrouter"]["cooldown_remaining_sec"] == 0

    calls.clear()
    parsed2, _, provider2 = router.generate_json("sys", "usr")
    assert provider2 == "openrouter"
    assert parsed2 is not None
    assert calls == ["openrouter"]


def test_cloud_router_respects_custom_open_source_first_order() -> None:
    s = Settings(
        AI_PROVIDER="auto",
        CLOUD_PROVIDER_ORDER="groq,openrouter,gemini",
        GEMINI_API_KEY="fake-gem",
        GROQ_API_KEY="fake-groq",
        OPENROUTER_API_KEY="fake-or",
    )
    gemini = GeminiMultimodalClient(s)
    groq = GroqOpenSourceClient(s)
    openrouter = OpenRouterFreeClient(s)

    groq.generate_json = lambda *a, **kw: ({"ok": True}, "llama-3.3-70b-versatile")  # type: ignore[method-assign]
    gemini.generate_json = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not call Gemini first"))  # type: ignore[method-assign]

    router = CloudAiRouter(s, gemini=gemini, groq=groq, openrouter=openrouter)
    parsed, label, provider = router.generate_json("sys", "usr")

    assert provider == "groq"
    assert label == "Groq (llama-3.3-70b-versatile)"
    assert parsed == {"ok": True}
    assert s.active_provider_name == "cloud_router"


def test_cloud_router_vision_ocr_failover_to_groq_and_openrouter(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "chem.jpg"
    Image.new("RGB", (120, 80), color=(255, 255, 255)).save(img_path)

    s = Settings(
        AI_PROVIDER="auto",
        GEMINI_API_KEY="fake-gem",
        GROQ_API_KEY="fake-groq",
        OPENROUTER_API_KEY="fake-or",
    )
    gemini = GeminiMultimodalClient(s)
    groq = GroqOpenSourceClient(s)
    openrouter = OpenRouterFreeClient(s)

    gemini.extract_visual_text = lambda _p: (_ for _ in ()).throw(RuntimeError("429 quota"))  # type: ignore[method-assign]
    groq.extract_visual_text = lambda _p: ("التحليل الكيميائي\nوصفي وكمي\nCOOH -> حمض", "qwen/qwen3.8-27b")  # type: ignore[method-assign]

    router = CloudAiRouter(s, gemini=gemini, groq=groq, openrouter=openrouter)
    text, label, provider = router.extract_visual_text(img_path)
    assert provider == "groq"
    assert "qwen3.8-27b" in label
    assert "التحليل الكيميائي" in text
    assert "COOH" in text


def test_groq_whisper_stt_parses_verbose_json_segments(monkeypatch, tmp_path: Path) -> None:
    audio_path = tmp_path / "lesson.mp3"
    audio_path.write_bytes(b"ID3" + b"\x00" * 512)

    s = Settings(GROQ_API_KEY="fake-groq", GROQ_STT_MODEL="whisper-large-v3-turbo")
    groq = GroqOpenSourceClient(s)

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self):
            return {
                "language": "arabic",
                "duration": 42.0,
                "segments": [
                    {"start": 0.0, "end": 12.0, "text": "أهلاً بكم في درس التحليل الكيميائي."},
                    {"start": 12.5, "end": 25.0, "text": "ينقسم إلى تحليل وصفي وتحليل كمي."},
                    {"start": 30.0, "end": 42.0, "text": "المركبات العضوية تحتوي على C و H."},
                ],
            }

    class _FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            assert url.endswith("/audio/transcriptions")
            return _FakeResp()

    monkeypatch.setattr("app.services.cloud_router.httpx.Client", _FakeHttpClient)

    res = groq.transcribe_audio_file(audio_path, language="ar", speaker="أ. أحمد")
    assert res.device == "cloud"
    assert "whisper-large-v3-turbo" in res.model
    assert res.detected_language == "ar"
    assert len(res.segments) == 2  # first 2 merged into one readable <=28s paragraph, 3rd starts next paragraph
    assert res.segments[0].timestamp == "00:00"
    assert "التحليل الكيميائي" in res.full_text
    assert res.segments[1].timestamp == "00:30"


def test_health_exposes_cloud_router_metadata() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "3.1.0"
    assert "free_cloud_router" in body["capabilities"]
    assert "cloud_router" in body
    assert set(body["cloud_router"]["providers"].keys()) == {"gemini", "groq", "openrouter"}
