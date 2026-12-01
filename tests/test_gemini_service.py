"""Unit tests for Google Gemini Native Multimodal Engine (STT, Vision OCR, LLM & Fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from app.core.config import Settings
from app.schemas.analysis import AnalysisJobCreateRequest, AnalysisSegmentInput
from app.services.document_loader import extract_document_segments
from app.services.gemini_service import GeminiMultimodalClient
from app.services.llm_service import LlmAnalysisEngine
from app.services.stt_service import HybridSttEngine


def test_gemini_provider_routing_modes() -> None:
    s_auto_no_key = Settings(_env_file=None, AI_PROVIDER="auto", GEMINI_API_KEY="")
    assert s_auto_no_key.use_gemini is False
    assert s_auto_no_key.active_provider_name == "local"

    s_auto_with_key = Settings(_env_file=None, AI_PROVIDER="auto", GEMINI_API_KEY="test-key-123")
    assert s_auto_with_key.use_gemini is True
    assert s_auto_with_key.active_provider_name == "gemini"

    s_local_forced = Settings(_env_file=None, AI_PROVIDER="local", GEMINI_API_KEY="test-key-123")
    assert s_local_forced.use_gemini is False
    assert s_local_forced.active_provider_name == "local"

    s_gemini_forced = Settings(_env_file=None, AI_PROVIDER="gemini", GEMINI_API_KEY="test-key-123")
    assert s_gemini_forced.use_gemini is True
    assert s_gemini_forced.active_provider_name == "gemini"


def test_gemini_model_404_automatically_falls_back() -> None:
    settings = Settings(
        AI_PROVIDER="gemini",
        GEMINI_API_KEY="fake-key",
        GEMINI_MODEL="gemini-expired-model",
        GEMINI_FALLBACK_MODELS="gemini-2.5-flash,gemini-2.0-flash",
    )
    client = GeminiMultimodalClient(settings)
    calls: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents, config):
            calls.append(model)
            if model == "gemini-expired-model":
                raise RuntimeError("404 NOT_FOUND: model gemini-expired-model is deprecated")
            return SimpleNamespace(text='{"ok": true, "answer": "البناء الضوئي"}')

        def list(self):
            return []

    client._client = SimpleNamespace(models=_FakeModels())
    parsed, used = client.generate_json("sys", "user")
    assert used == "gemini-2.5-flash"
    assert calls == ["gemini-expired-model", "gemini-2.5-flash"]
    assert isinstance(parsed, dict) and parsed["answer"] == "البناء الضوئي"


def test_gemini_native_stt_and_llm_analysis_pipeline(monkeypatch, tmp_path: Path) -> None:
    settings = Settings(
        AI_PROVIDER="gemini",
        GEMINI_API_KEY="fake-key",
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_STT_MODEL="gemini-2.5-flash",
    )
    gem = GeminiMultimodalClient(settings)

    class _FakeModels:
        def generate_content(self, *, model: str, contents, config):
            prompt_joined = " ".join(str(c) for c in contents)
            if "detected_language_name_ar" in prompt_joined:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "detected_language": "ar",
                            "detected_language_name_ar": "العربية (مصري + EN)",
                            "detected_language_name_en": "Arabic (Egyptian + EN)",
                            "language_probability": 0.99,
                            "segments": [
                                {
                                    "start_seconds": 0,
                                    "end_seconds": 24,
                                    "timestamp": "00:00",
                                    "text": "السلام عليكم، النهاردة هنشرح التفاعلات الضوئية في الثايلاكويد وإنتاج ATP و NADPH.",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            if "takeawaySummaryAr" in prompt_joined:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "overviewAr": "شرح وافٍ لعملية التفاعلات الضوئية داخل البلاستيدة الخضراء.",
                            "overviewEn": "Comprehensive explanation of light-dependent reactions.",
                            "sections": [
                                {
                                    "titleAr": "آلية التفاعلات الضوئية",
                                    "titleEn": "Light Reactions Mechanism",
                                    "timestamp": "00:00",
                                    "explanationAr": "يمتص الكلوروفيل في أغشية الثايلاكويد الطاقة الضوئية لتحويلها إلى جزيئات طاقة ATP و NADPH.",
                                    "explanationEn": "Chlorophyll in thylakoids converts light energy into ATP and NADPH.",
                                    "keyPointsAr": ["الموقع: أغشية الثايلاكويد", "النواتج: ATP و NADPH"],
                                    "exampleOrAnalogyAr": "مثل الخلايا الشمسية التي تحول الضوء إلى كهرباء.",
                                }
                            ],
                            "keyTerms": [
                                {"termAr": "الثايلاكويد", "termEn": "Thylakoid", "meaningAr": "أغشية تحتوي على الكلوروفيل."}
                            ],
                            "examTipsAr": ["تذكر أن التفاعلات الضوئية تحدث في الثايلاكويد وليس الستروما."],
                            "takeawaySummaryAr": "الضوء يتحول داخل الثايلاكويد إلى ATP و NADPH.",
                        },
                        ensure_ascii=False,
                    )
                )
            # Concept graph
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "label": "التفاعلات الضوئية",
                        "summary": "المرحلة الأولى من البناء الضوئي.",
                        "timestamp": "00:00",
                        "children": [
                            {
                                "label": "نواتج التفاعلات الضوئية",
                                "summary": "جزيئات الطاقة الناتجة من امتصاص الضوء.",
                                "timestamp": "00:00",
                                "children": [
                                    {"label": "ATP", "summary": "جزيء تخزين الطاقة الخلوية.", "timestamp": "00:00", "children": []},
                                    {"label": "NADPH", "summary": "مرافق إنزيمي ناقل للإلكترونات.", "timestamp": "00:00", "children": []},
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )

    gem._client = SimpleNamespace(models=_FakeModels())
    monkeypatch.setattr("app.services.gemini_service.get_gemini_client", lambda: gem)

    # 1. Native Gemini STT via HybridSttEngine
    wav_dummy = tmp_path / "lecture.wav"
    wav_dummy.write_bytes(b"RIFF" + b"\x00" * 64)
    stt_engine = HybridSttEngine(settings)
    stt_res = stt_engine.transcribe_file(wav_dummy, speaker="د. أحمد", context="الأحياء - البناء الضوئي")
    assert stt_res.device == "cloud"
    assert stt_res.model == "Gemini (gemini-2.5-flash)"
    assert "الثايلاكويد" in stt_res.segments[0].text
    assert "ATP" in stt_res.segments[0].text

    # 2. Gemini LLM Explanation + Deep Mind Map (must NOT touch local GPU model!)
    llm_engine = LlmAnalysisEngine(settings)
    analysis = llm_engine.analyze(
        AnalysisJobCreateRequest(
            title="البناء الضوئي",
            tasks=["explanation", "concept_graph"],
            segments=[
                AnalysisSegmentInput(
                    start_seconds=0,
                    end_seconds=24,
                    timestamp="00:00",
                    text=stt_res.segments[0].text,
                )
            ],
        )
    )
    assert llm_engine.is_loaded is False  # Zero local VRAM consumed!
    assert analysis.device == "cloud"
    assert analysis.model == "Gemini (gemini-2.5-flash)"
    assert analysis.explanation is not None
    assert len(analysis.explanation.sections) == 1
    assert "الخلايا الشمسية" in (analysis.explanation.sections[0].exampleOrAnalogyAr or "")
    assert analysis.concept_graph is not None
    assert len(analysis.concept_graph.children[0].children) == 2


def test_gemini_vision_ocr_extracts_arabic_and_equations(monkeypatch, tmp_path: Path) -> None:
    settings = Settings(AI_PROVIDER="gemini", GEMINI_API_KEY="fake-key")
    gem = GeminiMultimodalClient(settings)
    gem._client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text="معادلة البناء الضوئي:\n6CO2 + 6H2O -> C6H12O6 + 6O2"
            )
        )
    )
    monkeypatch.setattr("app.services.document_loader.get_settings", lambda: settings)
    monkeypatch.setattr("app.services.gemini_service.get_gemini_client", lambda: gem)

    img_path = tmp_path / "whiteboard.png"
    Image.new("RGB", (320, 120), color=(255, 255, 255)).save(img_path)

    segs = extract_document_segments(img_path, speaker_label="صورة السبورة")
    assert len(segs) == 1
    assert "البناء الضوئي" in segs[0].text
    assert "C6H12O6" in segs[0].text
