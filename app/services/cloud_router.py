"""Zero-Cost Multi-Provider Open-Source Cloud AI Router (Gemini Free + Groq Free + OpenRouter Free).

Routes every AI capability (Structured JSON LLM, Vision OCR, and Audio STT) across configured
zero-cost cloud providers with automatic failover and rate-limit cooldowns:

1. Google Gemini Free Tier (`GEMINI_API_KEY`, ~250-500 req/day, $0):
   - Native Arabic/Egyptian Audio STT, Vision Handwriting OCR, Deep JSON Mind Maps & Tutor Explanations
   - Includes Open-Source `gemma-4-31b-it` hosted free on Google AI Studio as fallback.
2. Groq Open-Source Free Tier (`GROQ_API_KEY`, ~1,000 req/day, $0, LPU 300+ tok/s):
   - Open-Source LLM JSON: `llama-3.3-70b-versatile`, `qwen/qwen3.8-27b`, `llama-3.1-8b-instant`
   - Open-Source Vision OCR: `qwen/qwen3.8-27b`, `meta-llama/llama-4-scout-17b-16e-instruct`
   - Open-Source Whisper LPU STT: `whisper-large-v3-turbo` / `whisper-large-v3` (200x real-time!)
3. OpenRouter Free Open-Source Gateway (`OPENROUTER_API_KEY`, 20+ `:free` models, $0):
   - Official `openrouter/free` auto-router + `google/gemma-3-27b-it:free` + `meta-llama/llama-3.3-70b-instruct:free`
   - Supports both structured JSON LLM and multimodal Vision OCR seamlessly.

Uses standard `httpx` (already installed) — zero extra heavy SDK dependencies.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

import httpx

from app.core.config import Settings, get_settings
from app.schemas.stt import TranscribeResult, TranscriptSegment
from app.services.gemini_service import (
    GeminiMultimodalClient,
    _format_ts,
    _parse_json_lenient,
    _probe_media_duration_seconds,
    get_gemini_client,
    guess_mime_type,
)

logger = logging.getLogger(__name__)

GROQ_MAX_AUDIO_BYTES = 24 * 1024 * 1024  # Groq Whisper API upload limit is 25 MB
VISION_MAX_IMAGE_SIDE = 2048
VISION_SYSTEM_PROMPT = (
    "You are an expert educational Vision OCR engine (Google NotebookLM quality). "
    "Read ALL Arabic and English handwritten student notebooks, classroom whiteboards, "
    "printed slides, chemical/math equations, and branched diagrams with near-100% accuracy.\n"
    "CRITICAL FILTERING RULES:\n"
    "1. COMPLETELY IGNORE non-educational UI chrome: phone status bars (clocks like 1:52, battery percentages like 70%, "
    "signal/Wi-Fi icons), gallery/carousel counters (like 17/2 or page dots), Android/iOS navigation buttons, "
    "volume/close icons, decorative stickers, and empty printed headers ('Subject:', 'Date:').\n"
    "2. Read cursive Arabic handwriting carefully using subject-matter context so every word is accurate.\n"
    "3. Preserve exact chemical formulas, ions, charges, and symbols verbatim (e.g., C, H, COOH, NH2, OH, M+, X-, ATP) "
    "and preserve arrow relationships clearly."
)
VISION_USER_PROMPT = (
    "Extract ALL educational study content from this image in clean, structured top-to-bottom reading order.\n"
    "Put the main top educational heading first on line 1. Preserve every sub-heading, comparison, question + answer, "
    "formula, and branched diagram. NEVER include phone status bars, navigation icons, stickers, or meta-commentary. "
    "Return ONLY the clean extracted study text."
)

THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
MULTISPACE_RE = re.compile(r"\s+")


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate_limit" in msg
        or "rate limit" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "too many requests" in msg
    )


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "per day" in msg
        or "rpd" in msg
        or "daily" in msg
        or "limit: 0" in msg
        or "tokens per day" in msg
    )


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "404" in msg
        or "model_not_found" in msg
        or "not found" in msg
        or "decommissioned" in msg
        or "deprecated" in msg
        or "does not exist" in msg
        or "no endpoints found" in msg
    )


def _encode_image_data_uri(file_path: Path) -> str:
    """Resize oversized photos safely and return a compact base64 data URI for OpenAI-compatible Vision APIs."""
    from PIL import Image, ImageOps

    with Image.open(file_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        max_side = max(w, h)
        if max_side > VISION_MAX_IMAGE_SIDE:
            scale = VISION_MAX_IMAGE_SIDE / float(max_side)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def _extract_openai_message_text(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") in ("text", "output_text")
        ]
        text = "\n".join(p for p in parts if p)
    else:
        text = ""
    return THINK_TAG_RE.sub("", text).strip()


class _OpenAICompatibleFreeClient:
    """Shared lightweight OpenAI-compatible REST client for Groq Free Tier & OpenRouter :free."""

    provider_name: str = "openai_compat"
    display_name: str = "OpenAI-Compatible"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_model: str,
        fallback_models: list[str],
        vision_model: str,
        vision_fallback_models: list[str],
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float = 90.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._base_url = base_url.rstrip("/")
        self._default_model = (default_model or "").strip()
        self._fallback_models = [m.strip() for m in fallback_models if m.strip()]
        self._vision_model = (vision_model or "").strip()
        self._vision_fallback_models = [m.strip() for m in vision_fallback_models if m.strip()]
        self._extra_headers = dict(extra_headers or {})
        self._timeout = timeout_seconds
        self._last_used_model: str | None = None
        self._last_error: str | None = None
        self._discovered_text_model: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def last_used_model(self) -> str | None:
        return self._last_used_model

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self._extra_headers)
        return headers

    def _discover_text_model(self) -> str | None:
        if self._discovered_text_model:
            return self._discovered_text_model
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(f"{self._base_url}/models", headers=self._headers())
                if resp.status_code != 200:
                    return None
                items = (resp.json() or {}).get("data") or []
            ids = [str(m.get("id") or "") for m in items if isinstance(m, dict) and m.get("id")]
            # Prefer strong open-source multilingual chat models (Qwen / Llama 70B / Gemma)
            preferred_patterns = ("qwen", "llama-3.3-70b", "gemma", "llama-4", "llama-3.1")
            for pat in preferred_patterns:
                for mid in ids:
                    low = mid.lower()
                    if pat in low and "whisper" not in low and "guard" not in low and "tts" not in low:
                        if self.provider_name == "openrouter" and not low.endswith(":free"):
                            continue
                        self._discovered_text_model = mid
                        return mid
        except Exception as exc:
            logger.debug("%s dynamic model discovery skipped: %s", self.display_name, exc)
        return None

    def _chat_with_fallback(
        self,
        *,
        messages: list[dict],
        candidate_models: list[str],
        json_mode: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> tuple[str, str]:
        if not self.is_configured:
            raise RuntimeError(f"{self.display_name} API key is not configured.")

        candidates = list(dict.fromkeys(m for m in candidate_models if m))
        if self._discovered_text_model and self._discovered_text_model not in candidates and not any(
            isinstance(m.get("content"), list) for m in messages
        ):
            candidates.append(self._discovered_text_model)

        last_exc: Exception | None = None
        tried: set[str] = set()
        idx = 0

        with httpx.Client(timeout=self._timeout) as client:
            while idx < len(candidates):
                model_name = candidates[idx]
                idx += 1
                if model_name in tried:
                    continue
                tried.add(model_name)

                body: dict = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    body["response_format"] = {"type": "json_object"}

                try:
                    resp = client.post(
                        f"{self._base_url}/chat/completions",
                        headers=self._headers(),
                        json=body,
                    )
                    # Some free open-source models reject response_format=json_object -> retry once without it
                    if resp.status_code == 400 and json_mode and "response_format" in resp.text.lower():
                        body.pop("response_format", None)
                        resp = client.post(
                            f"{self._base_url}/chat/completions",
                            headers=self._headers(),
                            json=body,
                        )
                    if resp.status_code >= 400:
                        raise RuntimeError(f"{resp.status_code} {resp.text[:350]}")

                    data = resp.json()
                    text = _extract_openai_message_text(data)
                    if not text:
                        raise RuntimeError(f"{self.display_name} model '{model_name}' returned an empty response.")

                    used_model = str(data.get("model") or model_name)
                    self._last_used_model = used_model
                    self._last_error = None
                    return text, used_model
                except Exception as exc:
                    last_exc = exc
                    self._last_error = str(exc)
                    if _is_model_unavailable_error(exc):
                        logger.warning("%s model '%s' unavailable (%s); trying next.", self.display_name, model_name, exc)
                        disc = self._discover_text_model()
                        if disc and disc not in tried and disc not in candidates:
                            candidates.append(disc)
                        continue
                    if _is_rate_limit_error(exc):
                        logger.warning("%s rate-limited on '%s' (%s).", self.display_name, model_name, exc)
                        # On Groq/OpenRouter, different model families have separate free quotas -> try next model
                        continue
                    logger.warning("%s call failed on '%s': %s", self.display_name, model_name, exc)

        raise RuntimeError(f"{self.display_name} request failed: {last_exc}") from last_exc

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int = 6144,
    ) -> tuple[dict | list | None, str]:
        candidates = [self._default_model, *self._fallback_models]
        raw_text, used_model = self._chat_with_fallback(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            candidate_models=candidates,
            json_mode=True,
            temperature=0.2,
            max_tokens=min(max_output_tokens, 8192),
        )
        return _parse_json_lenient(raw_text), used_model

    def extract_visual_text(self, file_path: Path) -> tuple[str, str]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            raise RuntimeError(f"{self.display_name} Vision OCR expects image files (not raw PDF).")
        data_uri = _encode_image_data_uri(file_path)
        candidates = [self._vision_model, *self._vision_fallback_models]
        text, used_model = self._chat_with_fallback(
            messages=[
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
            candidate_models=candidates,
            json_mode=False,
            temperature=0.1,
            max_tokens=4096,
        )
        return text.strip(), used_model


class GroqOpenSourceClient(_OpenAICompatibleFreeClient):
    """Groq Free Tier client: Open-Source Llama 3.3 70B / Qwen3 Vision / Whisper-Large-v3-Turbo LPU STT."""

    provider_name = "groq"
    display_name = "Groq"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        super().__init__(
            api_key=self.settings.groq_api_key,
            base_url=self.settings.groq_base_url,
            default_model=self.settings.groq_model,
            fallback_models=self.settings.groq_fallback_list,
            vision_model=self.settings.groq_vision_model,
            vision_fallback_models=self.settings.groq_vision_fallback_list,
        )

    def transcribe_audio_file(
        self,
        file_path: Path,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
        progress_cb: Callable[[int, str, str | None, float | None, int, int | None], None] | None = None,
    ) -> TranscribeResult:
        """Ultra-fast Open-Source Whisper-Large-v3-Turbo STT on Groq LPU (200x real-time, Free Tier)."""
        if not self.is_configured:
            raise RuntimeError("GROQ_API_KEY is not configured in Motafawweq-ai/.env.")

        size = file_path.stat().st_size
        if size > GROQ_MAX_AUDIO_BYTES:
            raise RuntimeError(
                f"File size ({size / (1024 * 1024):.1f} MB) exceeds Groq Whisper 24 MB upload limit."
            )

        started = time.perf_counter()
        duration_secs = _probe_media_duration_seconds(file_path)
        speaker_clean = (speaker or "المعلم").strip() or "المعلم"
        norm_lang = (language or "").strip().lower()
        if norm_lang in ("", "auto", "detect", "any"):
            norm_lang = ""

        if progress_cb:
            progress_cb(30, "transcribing", norm_lang or None, None, 0, duration_secs or None)

        stt_models = list(
            dict.fromkeys([self.settings.groq_stt_model.strip(), "whisper-large-v3-turbo", "whisper-large-v3"])
        )
        mime = guess_mime_type(file_path)
        headers = {"Authorization": f"Bearer {self._api_key}"}

        last_exc: Exception | None = None
        payload: dict | None = None
        used_model = stt_models[0]

        with httpx.Client(timeout=120.0) as client:
            for model_name in stt_models:
                if not model_name:
                    continue
                data_fields: list[tuple[str, str]] = [
                    ("model", model_name),
                    ("response_format", "verbose_json"),
                    ("timestamp_granularities[]", "segment"),
                    ("temperature", "0"),
                ]
                if norm_lang:
                    data_fields.append(("language", norm_lang[:5]))
                if context and context.strip():
                    data_fields.append(("prompt", context.strip()[:220]))

                try:
                    with file_path.open("rb") as fh:
                        resp = client.post(
                            f"{self._base_url}/audio/transcriptions",
                            headers=headers,
                            data=data_fields,
                            files={"file": (file_path.name, fh, mime)},
                        )
                    if resp.status_code >= 400:
                        raise RuntimeError(f"{resp.status_code} {resp.text[:350]}")
                    payload = resp.json()
                    used_model = model_name
                    self._last_used_model = used_model
                    self._last_error = None
                    break
                except Exception as exc:
                    last_exc = exc
                    self._last_error = str(exc)
                    logger.warning("Groq Whisper STT failed on '%s': %s", model_name, exc)

        if not isinstance(payload, dict):
            raise RuntimeError(f"Groq Whisper STT failed: {last_exc}") from last_exc

        if progress_cb:
            progress_cb(90, "post_processing", norm_lang or None, None, 0, duration_secs or None)

        raw_lang = str(payload.get("language") or norm_lang or "ar").strip().lower()
        det_lang = "ar" if raw_lang.startswith("arab") or raw_lang == "ar" else raw_lang[:10]
        raw_segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []

        # Merge short Whisper segments into readable 18-30s study paragraphs
        segments: list[TranscriptSegment] = []
        buf_texts: list[str] = []
        buf_start = 0.0
        buf_end = 0.0

        def _flush_buf() -> None:
            if not buf_texts:
                return
            merged_txt = MULTISPACE_RE.sub(" ", " ".join(buf_texts)).strip()
            if not merged_txt:
                buf_texts.clear()
                return
            s_int = max(0, int(round(buf_start)))
            e_int = max(s_int, int(round(buf_end)))
            segments.append(
                TranscriptSegment(
                    start_seconds=s_int,
                    end_seconds=e_int,
                    start_exact=round(buf_start, 2),
                    end_exact=round(buf_end, 2),
                    timestamp=_format_ts(s_int),
                    speaker=speaker_clean,
                    text=merged_txt,
                    language=det_lang,
                )
            )
            buf_texts.clear()

        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            txt = MULTISPACE_RE.sub(" ", str(item.get("text") or "")).strip()
            if not txt:
                continue
            st = max(0.0, float(item.get("start") or 0.0))
            en = max(st, float(item.get("end") or st))
            if not buf_texts:
                buf_start = st
                buf_end = en
                buf_texts.append(txt)
            elif (en - buf_start) <= 28.0 and sum(len(x) for x in buf_texts) + len(txt) <= 420:
                buf_end = en
                buf_texts.append(txt)
            else:
                _flush_buf()
                buf_start = st
                buf_end = en
                buf_texts.append(txt)
        _flush_buf()

        if not segments:
            plain = MULTISPACE_RE.sub(" ", str(payload.get("text") or "")).strip()
            if not plain:
                raise RuntimeError("No clear speech detected by Groq Whisper.")
            dur_val = max(duration_secs, int(round(float(payload.get("duration") or 0))))
            segments.append(
                TranscriptSegment(
                    start_seconds=0,
                    end_seconds=dur_val,
                    start_exact=0.0,
                    end_exact=float(dur_val),
                    timestamp="00:00",
                    speaker=speaker_clean,
                    text=plain,
                    language=det_lang,
                )
            )

        final_dur = max(
            duration_secs,
            int(round(float(payload.get("duration") or 0))),
            max((s.end_seconds for s in segments), default=0),
        )
        full_text = "\n\n".join(s.text for s in segments).strip()
        elapsed = round(time.perf_counter() - started, 2)

        return TranscribeResult(
            model=f"Groq ({used_model})",
            device="cloud",
            compute_type="lpu",
            detected_language=det_lang,
            detected_language_name_ar="العربية" if det_lang == "ar" else det_lang.upper(),
            detected_language_name_en="Arabic" if det_lang == "ar" else det_lang.upper(),
            language_probability=0.96,
            duration_seconds=final_dur,
            processing_seconds=elapsed,
            full_text=full_text,
            segments=segments,
        )


class OpenRouterFreeClient(_OpenAICompatibleFreeClient):
    """OpenRouter Zero-Cost (`:free`) Open-Source Gateway client (Qwen, Gemma, Llama via `openrouter/free`)."""

    provider_name = "openrouter"
    display_name = "OpenRouter"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        super().__init__(
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.openrouter_base_url,
            default_model=self.settings.openrouter_model,
            fallback_models=self.settings.openrouter_fallback_list,
            vision_model=self.settings.openrouter_vision_model,
            vision_fallback_models=self.settings.openrouter_vision_fallback_list,
            extra_headers={
                "HTTP-Referer": "https://motafawweq.edu",
                "X-Title": "Motafawweq AI LMS",
            },
        )


class CloudAiRouter:
    """Automatic zero-cost multi-provider cloud router with rate-limit cooldowns & instant failover."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        gemini: GeminiMultimodalClient | None = None,
        groq: GroqOpenSourceClient | None = None,
        openrouter: OpenRouterFreeClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._gemini_override = gemini
        self.groq = groq or GroqOpenSourceClient(self.settings)
        self.openrouter = openrouter or OpenRouterFreeClient(self.settings)
        self._lock = threading.Lock()
        self._cooldown_until: dict[str, float] = {}
        self._last_used_provider: str | None = None
        self._last_used_model: str | None = None
        self._last_error: str | None = None

    @property
    def gemini(self) -> GeminiMultimodalClient:
        if self._gemini_override is not None:
            return self._gemini_override
        import app.services.gemini_service as gemini_mod

        return gemini_mod.get_gemini_client()

    def _client_map(self) -> dict[str, object]:
        return {
            "gemini": self.gemini,
            "groq": self.groq,
            "openrouter": self.openrouter,
        }

    def configured_providers(self) -> list[str]:
        clients = self._client_map()
        out: list[str] = []
        for name in self.settings.cloud_provider_list:
            client = clients.get(name)
            if client is not None and getattr(client, "is_configured", False):
                out.append(name)
        return out

    @property
    def is_active(self) -> bool:
        return self.settings.use_cloud and len(self.configured_providers()) > 0

    def _mark_cooldown(self, provider: str, exc: Exception) -> None:
        if not _is_rate_limit_error(exc):
            return
        seconds = 300.0 if _is_daily_quota_error(exc) else 60.0
        with self._lock:
            self._cooldown_until[provider] = time.time() + seconds
        logger.warning(
            "Provider '%s' hit free-tier rate limit; cooling down for %ds and failing over.",
            provider,
            int(seconds),
        )

    def _cooldown_remaining(self, provider: str) -> int:
        with self._lock:
            until = self._cooldown_until.get(provider, 0.0)
        rem = int(round(until - time.time()))
        return max(0, rem)

    def _ordered_candidates(self, capability: str) -> list[str]:
        """Return configured providers supporting `capability`, putting non-cooled-down providers first."""
        configured = self.configured_providers()
        if capability == "stt":
            configured = [p for p in configured if p in ("gemini", "groq")]
        ready = [p for p in configured if self._cooldown_remaining(p) == 0]
        cooling = [p for p in configured if self._cooldown_remaining(p) > 0]
        return ready + cooling

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        prefer_pro: bool = False,
        max_output_tokens: int = 8192,
    ) -> tuple[dict | list | None, str, str]:
        """Run structured JSON generation across Gemini Free -> Groq Open-Source -> OpenRouter Free."""
        candidates = self._ordered_candidates("llm")
        if not candidates:
            raise RuntimeError("No cloud AI provider keys are configured in Motafawweq-ai/.env.")

        last_exc: Exception | None = None
        for provider in candidates:
            try:
                if provider == "gemini":
                    parsed, model_name = self.gemini.generate_json(
                        system_prompt,
                        user_prompt,
                        prefer_pro=prefer_pro,
                        max_output_tokens=max_output_tokens,
                    )
                    label = f"Gemini ({model_name})"
                elif provider == "groq":
                    parsed, model_name = self.groq.generate_json(
                        system_prompt,
                        user_prompt,
                        max_output_tokens=max_output_tokens,
                    )
                    label = f"Groq ({model_name})"
                else:
                    parsed, model_name = self.openrouter.generate_json(
                        system_prompt,
                        user_prompt,
                        max_output_tokens=max_output_tokens,
                    )
                    label = f"OpenRouter ({model_name})"

                if parsed is None:
                    raise RuntimeError(f"{label} returned unparseable JSON.")

                self._last_used_provider = provider
                self._last_used_model = label
                self._last_error = None
                return parsed, label, provider
            except Exception as exc:
                last_exc = exc
                self._last_error = f"{provider}: {exc}"
                self._mark_cooldown(provider, exc)
                logger.warning("Cloud router LLM provider '%s' failed (%s); trying next provider.", provider, exc)

        raise RuntimeError(f"All free cloud LLM providers failed: {last_exc}") from last_exc

    def extract_visual_text(self, file_path: Path) -> tuple[str, str, str]:
        """Run Vision OCR across Gemini Vision -> Groq Multimodal -> OpenRouter Free Vision."""
        candidates = self._ordered_candidates("vision")
        if not candidates:
            raise RuntimeError("No cloud Vision AI provider keys are configured.")

        last_exc: Exception | None = None
        for provider in candidates:
            try:
                if provider == "gemini":
                    text = self.gemini.extract_visual_text(file_path)
                    model_name = self.gemini.last_used_model or self.settings.gemini_stt_model
                    label = f"Gemini ({model_name})"
                elif provider == "groq":
                    text, model_name = self.groq.extract_visual_text(file_path)
                    label = f"Groq ({model_name})"
                else:
                    text, model_name = self.openrouter.extract_visual_text(file_path)
                    label = f"OpenRouter ({model_name})"

                if not text or not text.strip():
                    raise RuntimeError(f"{label} returned empty Vision OCR output.")

                self._last_used_provider = provider
                self._last_used_model = label
                self._last_error = None
                return text.strip(), label, provider
            except Exception as exc:
                last_exc = exc
                self._last_error = f"{provider}: {exc}"
                self._mark_cooldown(provider, exc)
                logger.warning("Cloud router Vision provider '%s' failed (%s); trying next provider.", provider, exc)

        raise RuntimeError(f"All free cloud Vision providers failed: {last_exc}") from last_exc

    def transcribe_audio_file(
        self,
        file_path: Path,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
        progress_cb: Callable[[int, str, str | None, float | None, int, int | None], None] | None = None,
    ) -> TranscribeResult:
        """Run Speech-to-Text across Gemini Native Audio -> Groq Whisper-Large-v3-Turbo LPU."""
        candidates = self._ordered_candidates("stt")
        if not candidates:
            raise RuntimeError("No cloud STT provider keys are configured.")

        last_exc: Exception | None = None
        for provider in candidates:
            try:
                if provider == "gemini":
                    res = self.gemini.transcribe_audio_file(
                        file_path,
                        language=language,
                        speaker=speaker,
                        context=context,
                        progress_cb=progress_cb,
                    )
                else:
                    res = self.groq.transcribe_audio_file(
                        file_path,
                        language=language,
                        speaker=speaker,
                        context=context,
                        progress_cb=progress_cb,
                    )
                self._last_used_provider = provider
                self._last_used_model = res.model
                self._last_error = None
                return res
            except Exception as exc:
                last_exc = exc
                self._last_error = f"{provider}: {exc}"
                self._mark_cooldown(provider, exc)
                logger.warning("Cloud router STT provider '%s' failed (%s); trying next provider.", provider, exc)

        raise RuntimeError(f"All free cloud STT providers failed: {last_exc}") from last_exc

    def health_snapshot(self) -> dict:
        configured = self.configured_providers()
        return {
            "active": self.is_active,
            "provider_order": self.settings.cloud_provider_list,
            "configured_providers": configured,
            "allow_local_fallback": self.settings.gemini_allow_local_fallback,
            "last_used_provider": self._last_used_provider,
            "last_used_model": self._last_used_model,
            "last_error": self._last_error,
            "providers": {
                "gemini": {
                    "configured": self.gemini.is_configured,
                    "model": self.settings.gemini_model,
                    "fallback_models": self.settings.gemini_fallback_list,
                    "cooldown_remaining_sec": self._cooldown_remaining("gemini"),
                    "last_used_model": self.gemini.last_used_model,
                    "last_error": self.gemini.last_error,
                },
                "groq": {
                    "configured": self.groq.is_configured,
                    "model": self.settings.groq_model,
                    "vision_model": self.settings.groq_vision_model,
                    "stt_model": self.settings.groq_stt_model,
                    "cooldown_remaining_sec": self._cooldown_remaining("groq"),
                    "last_used_model": self.groq.last_used_model,
                    "last_error": self.groq.last_error,
                },
                "openrouter": {
                    "configured": self.openrouter.is_configured,
                    "model": self.settings.openrouter_model,
                    "vision_model": self.settings.openrouter_vision_model,
                    "cooldown_remaining_sec": self._cooldown_remaining("openrouter"),
                    "last_used_model": self.openrouter.last_used_model,
                    "last_error": self.openrouter.last_error,
                },
            },
        }


_router_singleton: CloudAiRouter | None = None
_router_lock = threading.Lock()


def get_cloud_router() -> CloudAiRouter:
    global _router_singleton
    if _router_singleton is None:
        with _router_lock:
            if _router_singleton is None:
                _router_singleton = CloudAiRouter(get_settings())
    return _router_singleton
