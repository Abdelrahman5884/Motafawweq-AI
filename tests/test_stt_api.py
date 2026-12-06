"""Unit & API tests for Motafawweq AI Speech-to-Text microservice."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.services.media_loader import decode_and_prepare_audio, validate_embed_url
from app.services.stt_service import (
    clean_segment_text,
    format_timestamp,
    merge_raw_segments,
    should_route_to_arabic_engine,
)
from app.services.vad_chunker import segment_speech_with_vad


def test_health_endpoint_is_accessible() -> None:
    client = TestClient(app)
    # Public liveness probe exposes minimal fields only
    pub = client.get("/health")
    assert pub.status_code == 200
    assert pub.json()["status"] == "ok"
    assert "stt" not in pub.json()

    # Authenticated internal probe returns full telemetry & capabilities
    secret = get_settings().ai_internal_secret
    resp = client.get("/health", headers={"X-AI-Internal-Secret": secret})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "speech_to_text" in body["capabilities"]
    assert "stt" in body


def test_stt_endpoint_requires_internal_secret() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/stt/jobs/nonexistent")
    assert resp.status_code == 401

    secret = get_settings().ai_internal_secret
    resp_auth = client.get(
        "/api/v1/stt/jobs/nonexistent",
        headers={"X-AI-Internal-Secret": secret},
    )
    assert resp_auth.status_code == 404


def test_embed_url_ssrf_validation() -> None:
    assert validate_embed_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ").startswith("https://")
    assert validate_embed_url("https://youtu.be/dQw4w9WgXcQ").startswith("https://")
    assert validate_embed_url("https://vimeo.com/123456789").startswith("https://")

    for unsafe in (
        "http://www.youtube.com/watch?v=abc",
        "https://127.0.0.1:8000/secret",
        "https://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "https://evil.example.com/audio.mp3",
    ):
        with pytest.raises(ValueError):
            validate_embed_url(unsafe)


def test_clean_segment_text_and_hallucination_guard() -> None:
    assert clean_segment_text("  أهلاً   بيكم  في  الدرس  ", 0.05) == "أهلاً بيكم في الدرس"
    assert clean_segment_text("السلام عليكم ،كيف الحال ؟تمام .", 0.05) == "السلام عليكم، كيف الحال؟ تمام."
    assert clean_segment_text("اشتركوا في القناة", 0.65) == ""
    assert clean_segment_text("Thank you for watching.", 0.50) == ""
    assert clean_segment_text("كلمة كلمة كلمة كلمة كلمة", 0.05) == "كلمة"


def test_merge_raw_segments_preserves_multilingual_paragraphs_and_timestamps() -> None:
    raw = [
        {"start": 0.0, "end": 4.2, "text": "أهلاً بيكم النهاردة هنشرح قانون أوم.", "language": "ar"},
        {"start": 4.5, "end": 9.8, "text": "Ohm's Law says V equals I times R.", "language": "en"},
        {"start": 14.0, "end": 18.5, "text": "نكمل الجزء الثاني بعد الفاصل.", "language": "ar"},
    ]
    merged = merge_raw_segments(raw, speaker="د. سارة", default_language="ar")
    assert len(merged) == 2
    assert merged[0].timestamp == "00:00"
    assert "قانون أوم" in merged[0].text
    assert "Ohm's Law" in merged[0].text
    assert merged[1].timestamp == "00:14"
    assert merged[1].start_seconds == 14
    assert format_timestamp(3665) == "01:01:05"


def test_decode_and_prepare_audio_decodes_real_wav(tmp_path) -> None:
    import math
    import struct
    import wave

    wav_file = tmp_path / "tone.wav"
    sample_rate = 44100
    duration = 1.0
    n_samples = int(sample_rate * duration)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<hh", val, val))
        wf.writeframes(bytes(frames))

    audio, dur = decode_and_prepare_audio(wav_file)
    assert 0.95 <= dur <= 1.05
    assert audio.ndim == 1
    assert abs(audio.shape[0] - 16000) < 200


def test_hybrid_routing_routes_arabic_and_code_switching_to_qwencleo() -> None:
    # Explicit Arabic -> QwenCleo
    assert should_route_to_arabic_engine("ar", None, None) is True
    # Explicit English / French -> Whisper large-v3
    assert should_route_to_arabic_engine("en", "ar", [("ar", 0.95)]) is False
    assert should_route_to_arabic_engine("fr", None, None) is False
    # Auto-detected Arabic -> QwenCleo
    assert should_route_to_arabic_engine(None, "ar", [("ar", 0.92), ("en", 0.06)]) is True
    # Auto-detected code-switching (English opening + Egyptian Arabic >= 25%) -> QwenCleo
    assert should_route_to_arabic_engine(None, "en", [("en", 0.62), ("ar", 0.34)]) is True
    # Pure English -> Whisper large-v3
    assert should_route_to_arabic_engine(None, "en", [("en", 0.99), ("ar", 0.002)]) is False


def test_vad_chunker_bounds_long_audio() -> None:
    import numpy as np

    # 45 seconds of synthetic audio -> should split into bounded <= 24s chunks
    rng = np.random.default_rng(42)
    audio = (rng.normal(0, 0.08, 16000 * 45)).astype(np.float32)
    chunks = segment_speech_with_vad(audio, max_chunk_sec=24.0)
    assert len(chunks) >= 2
    for ch in chunks:
        assert (ch.end_sec - ch.start_sec) <= 24.5
        assert ch.audio.ndim == 1


