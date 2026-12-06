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
    from app.core.config import get_settings

    client = TestClient(app)
    secret = get_settings().ai_internal_secret
    res = client.get("/health", headers={"X-AI-Internal-Secret": secret})
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "3.2.0"
    assert "free_cloud_router" in body["capabilities"]
    assert "content_hash_cache" in body["capabilities"]
    assert "multi_key_pool" in body["capabilities"]
    assert "cache" in body
    assert "cloud_router" in body
    assert set(body["cloud_router"]["providers"].keys()) == {"gemini", "groq", "openrouter", "cerebras", "nvidia"}


def test_persistent_ai_cache_hits_and_tracks_tokens_saved(tmp_path: Path) -> None:
    from app.services.ai_cache import PersistentAiCache, hash_text_key

    s = Settings(AI_CACHE_ENABLED=True, AI_CACHE_TTL_SECONDS=3600, AI_CACHE_MAX_ENTRIES=100)
    cache = PersistentAiCache(s, db_path=tmp_path / "test_cache.sqlite")
    key = hash_text_key("analysis", "ar", "التحليل الكيميائي")

    assert cache.get("analysis", key) is None
    cache.set("analysis", key, {"labelAr": "التحليل الكيميائي"}, estimated_tokens=4500)

    hit = cache.get("analysis", key)
    assert hit == {"labelAr": "التحليل الكيميائي"}
    st = cache.stats()
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["estimated_tokens_saved"] == 4500
    assert st["entries"] == 1


def test_multi_key_pool_rotates_on_429_and_five_provider_failover(monkeypatch) -> None:
    s = Settings(
        AI_PROVIDER="auto",
        CLOUD_PROVIDER_ORDER="gemini,groq,openrouter,cerebras,nvidia",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        OPENROUTER_API_KEY="",
        OPENROUTER_API_KEYS="",
        GROQ_API_KEY="gsk_key_1",
        GROQ_API_KEYS="gsk_key_2,gsk_key_3",
        CEREBRAS_API_KEY="cbr_key_1",
        NVIDIA_API_KEY="nv_key_1",
    )
    assert s.groq_key_pool == ["gsk_key_1", "gsk_key_2", "gsk_key_3"]
    assert s.configured_cloud_providers == ["groq", "cerebras", "nvidia"]

    groq = GroqOpenSourceClient(s)
    used_auth_headers: list[str] = []

    class _Resp:
        def __init__(self, code: int, data: dict | None = None, text: str = ""):
            self.status_code = code
            self._data = data or {}
            self.text = text

        def json(self):
            return self._data

    class _FakeHttp:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, headers=None, json=None):
            auth = (headers or {}).get("Authorization", "")
            used_auth_headers.append(auth)
            if "gsk_key_1" in auth:
                return _Resp(429, text="429 rate_limit_exceeded: tokens per minute")
            return _Resp(
                200,
                data={
                    "model": "llama-3.3-70b-versatile",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                },
            )

    monkeypatch.setattr("app.services.cloud_router.httpx.Client", _FakeHttp)
    parsed, model = groq.generate_json("sys", "usr")
    assert parsed == {"ok": True}
    assert model == "llama-3.3-70b-versatile"
    assert len(used_auth_headers) == 2
    assert "gsk_key_1" in used_auth_headers[0]
    assert "gsk_key_2" in used_auth_headers[1]


def test_multi_task_prompt_fusion_derives_chapters_and_summary_free_from_explanation(monkeypatch) -> None:
    from app.schemas.analysis import AnalysisJobCreateRequest, AnalysisSegmentInput
    from app.services.llm_service import LlmAnalysisEngine

    s = Settings(AI_PROVIDER="cloud", GEMINI_API_KEY="fake-key", AI_CACHE_ENABLED=False)
    llm_calls: list[str] = []

    class _FakeGemini(GeminiMultimodalClient):
        @property
        def is_configured(self) -> bool:
            return True

        def generate_json(self, system_prompt, user_prompt, **kwargs):
            llm_calls.append("call")
            return (
                {
                    "overviewAr": "شرح شامل للتحليل الكيميائي الوصفي والكمي.",
                    "overviewEn": "Complete guide to chemical analysis.",
                    "sections": [
                        {
                            "titleAr": "التحليل الوصفي",
                            "titleEn": "Qualitative Analysis",
                            "timestamp": "00:00",
                            "explanationAr": "التعرف على مكونات المادة الأساسية.",
                            "keyPointsAr": ["يسبق التحليل الكمي"],
                        },
                        {
                            "titleAr": "التحليل الكمي",
                            "titleEn": "Quantitative Analysis",
                            "timestamp": "00:30",
                            "explanationAr": "التعرف على نسبة كل مكون.",
                            "keyPointsAr": ["يحدد النسب بدقة"],
                        },
                    ],
                    "keyTerms": [],
                    "examTipsAr": ["فرق بين الوصفي والكمي"],
                    "takeawaySummaryAr": "الوصفي أولاً ثم الكمي.",
                },
                "gemini-2.5-flash",
            )

    fake_gem = _FakeGemini(s)
    monkeypatch.setattr("app.services.gemini_service.get_gemini_client", lambda: fake_gem)

    engine = LlmAnalysisEngine(s)
    req = AnalysisJobCreateRequest(
        title="التحليل الكيميائي",
        language="ar",
        tasks=["explanation", "chapters", "summary"],
        segments=[
            AnalysisSegmentInput(start_seconds=0, end_seconds=25, timestamp="00:00", text="التحليل الوصفي يتعرف على مكونات المادة"),
            AnalysisSegmentInput(start_seconds=30, end_seconds=55, timestamp="00:30", text="التحليل الكمي يحدد نسبة كل مكون"),
        ],
    )
    res = engine.analyze(req)
    # Only ONE single LLM API call should have been made for all 3 tasks (explanation + chapters + summary)!
    assert len(llm_calls) == 1
    assert res.explanation is not None
    assert len(res.chapters) == 2
    assert res.chapters[0].title_ar == "التحليل الوصفي"
    assert res.chapters[1].title_ar == "التحليل الكمي"
    assert "للتحليل الكيميائي" in (res.summary_ar or "")
