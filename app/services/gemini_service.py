"""Google Gemini Native Multimodal AI Engine (NotebookLM-Grade Arabic Audio, Vision & Structured Reasoning).

Uses the official `google-genai` SDK to power:
1. Native Multimodal Speech-to-Text (Egyptian Arabic + MSA + English technical code-switching + 99+ languages)
   directly from audio/video files with accurate timestamps and near-human accuracy.
2. Native Multimodal Vision & Scanned PDF OCR (handwritten Arabic whiteboards, math/chemistry formulas, diagrams).
3. NotebookLM-Grade Deep Structured JSON Generation (Full Private-Tutor Lecture Explanations, Deep Multi-Level
   Concept Maps, Smart Chapters, Exam-Level MCQs, Arabic Proofreading, and Student Weak-Area Coaching).

Includes automatic model fallback & dynamic model discovery so API model updates never break production.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Callable

from app.core.config import Settings, get_settings
from app.schemas.stt import TranscribeResult, TranscriptSegment

logger = logging.getLogger(__name__)

INLINE_MAX_BYTES = 18 * 1024 * 1024  # 18 MB inline threshold; larger files use Gemini Files API

MIME_BY_EXTENSION: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".pdf": "application/pdf",
}

CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
MULTISPACE_RE = re.compile(r"\s+")


def guess_mime_type(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext in MIME_BY_EXTENSION:
        return MIME_BY_EXTENSION[ext]
    guessed, _ = mimetypes.guess_type(str(file_path))
    return guessed or "application/octet-stream"


def _parse_json_lenient(raw_text: str) -> dict | list | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    m = CODE_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Trim around outermost braces/brackets and strip trailing commas
    first_obj = text.find("{")
    first_arr = text.find("[")
    starts = [i for i in (first_obj, first_arr) if i != -1]
    if not starts:
        return None
    start = min(starts)
    end_char = "}" if text[start] == "{" else "]"
    end = text.rfind(end_char)
    if end <= start:
        return None
    candidate = TRAILING_COMMA_RE.sub(r"\1", text[start : end + 1])
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _parse_ts_seconds(raw_val: object, fallback: int = 0) -> int:
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return max(0, int(round(raw_val)))
    raw = str(raw_val or "").strip()
    if not raw:
        return max(0, fallback)
    if raw.isdigit():
        return max(0, int(raw))
    parts = raw.split(":")
    try:
        nums = [int(float(p.strip())) for p in parts]
    except ValueError:
        return max(0, fallback)
    if len(nums) == 2:
        return max(0, nums[0] * 60 + nums[1])
    if len(nums) == 3:
        return max(0, nums[0] * 3600 + nums[1] * 60 + nums[2])
    return max(0, fallback)


def _format_ts(seconds: int) -> str:
    safe = max(0, int(seconds))
    h, rem = divmod(safe, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _probe_media_duration_seconds(file_path: Path) -> int:
    """Fast container duration probe via PyAV without decoding all samples."""
    try:
        import av

        with av.open(str(file_path), mode="r") as container:
            if container.duration and container.duration > 0:
                return max(1, int(round(container.duration / 1_000_000.0)))
            for stream in container.streams:
                if stream.type == "audio" and stream.duration and stream.time_base:
                    return max(1, int(round(float(stream.duration * stream.time_base))))
    except Exception:
        pass
    return 0


def _is_model_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "404" in msg
        or "not_found" in msg
        or "not found" in msg
        or "is not supported for generatecontent" in msg
        or "deprecated" in msg
    )


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "503" in msg
        or "unavailable" in msg
        or "overloaded" in msg
        or "deadline_exceeded" in msg
        or "timeout" in msg
    )


class GeminiMultimodalClient:
    """Thread-safe Google Gemini client for NotebookLM-grade STT, Vision OCR, and JSON LLM tasks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._client = None
        self._clients_by_key: dict[str, object] = {}
        self._key_cooldown_until: dict[str, float] = {}
        self._key_rr_cursor: int = 0
        self._discovered_flash_model: str | None = None
        self._last_used_model: str | None = None
        self._last_error: str | None = None

    @property
    def key_pool(self) -> list[str]:
        return self.settings.gemini_key_pool

    @property
    def is_configured(self) -> bool:
        return len(self.key_pool) > 0

    @property
    def is_active(self) -> bool:
        return self.settings.use_gemini and self.is_configured

    @property
    def last_used_model(self) -> str | None:
        return self._last_used_model

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _ordered_keys(self) -> list[str]:
        keys = self.key_pool
        if not keys:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured in Motafawweq-ai/.env. "
                "Get a free API key at https://aistudio.google.com/apikey."
            )
        now = time.time()
        with self._lock:
            start = self._key_rr_cursor % len(keys)
            self._key_rr_cursor += 1
            rotated = keys[start:] + keys[:start]
            ready = [k for k in rotated if self._key_cooldown_until.get(k, 0.0) <= now]
            cooling = [k for k in rotated if self._key_cooldown_until.get(k, 0.0) > now]
        return ready + cooling

    def _get_client_for_key(self, api_key: str):
        cached = self._clients_by_key.get(api_key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._clients_by_key.get(api_key)
            if cached is not None:
                return cached
            from google import genai
            from google.genai import types

            # google-genai>=3.x defaults to v1 where system_instruction & structured outputs are rejected;
            # pin v1beta explicitly with a bounded timeout so requests never hang worker threads.
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1beta", timeout=90_000),
            )
            self._clients_by_key[api_key] = client
            return client

    def _get_client(self):
        if self._client is not None:
            return self._client
        return self._get_client_for_key(self._ordered_keys()[0])

    def _discover_available_flash_model(self, client) -> str | None:
        """Dynamically query Gemini API for the newest stable available Flash model if static aliases rotate."""
        if self._discovered_flash_model:
            return self._discovered_flash_model
        try:
            candidates: list[str] = []
            for m in client.models.list():
                name = str(getattr(m, "name", "") or "").replace("models/", "")
                low = name.lower()
                methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
                if "gemini" in low and "flash" in low and "embedding" not in low:
                    if not methods or any("generatecontent" in str(a).lower() for a in methods):
                        candidates.append(name)
            if candidates:
                excluded = ("lite", "image", "tts", "preview", "omni", "exp", "audio", "live")
                stable = [c for c in candidates if not any(bad in c.lower() for bad in excluded)]
                pool = stable or [c for c in candidates if "image" not in c.lower() and "tts" not in c.lower()] or candidates

                def _version_key(model_id: str) -> tuple[int, ...]:
                    nums = [int(x) for x in re.findall(r"\d+", model_id)]
                    return tuple(nums) if nums else (0,)

                pool.sort(key=_version_key, reverse=True)
                self._discovered_flash_model = pool[0]
                logger.info("Dynamically discovered active Gemini model: %s", self._discovered_flash_model)
                return self._discovered_flash_model
        except Exception as exc:
            logger.debug("Gemini dynamic model discovery skipped: %s", exc)
        return None

    def _candidate_models(self, preferred: str, *, prefer_pro: bool = False) -> list[str]:
        ordered: list[str] = []
        if prefer_pro and self.settings.gemini_pro_model:
            ordered.append(self.settings.gemini_pro_model.strip())
        if preferred:
            ordered.append(preferred.strip())
        if self.settings.gemini_model:
            ordered.append(self.settings.gemini_model.strip())
        ordered.extend(self.settings.gemini_fallback_list)
        # Built-in safety net of current stable Flash + Google-hosted Open-Source Gemma 3 27B
        ordered.extend(["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemma-3-27b-it"])
        if self._discovered_flash_model:
            ordered.append(self._discovered_flash_model)
        # Preserve order, remove duplicates & empties
        return list(dict.fromkeys(m for m in ordered if m))

    def _call_with_fallback(
        self,
        *,
        contents: list,
        system_instruction: str,
        preferred_model: str,
        prefer_pro: bool = False,
        response_mime_type: str | None = "application/json",
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> tuple[str, str]:
        """Invoke Gemini `generate_content` with automatic retries on transient errors and model fallback."""
        from google.genai import types

        candidates = self._candidate_models(preferred_model, prefer_pro=prefer_pro)
        base_config_kwargs: dict = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": min(
                max_output_tokens or self.settings.gemini_max_output_tokens,
                self.settings.gemini_max_output_tokens,
            ),
        }
        if response_mime_type:
            base_config_kwargs["response_mime_type"] = response_mime_type

        # Support multi-key pool rotation (when GEMINI_API_KEYS has multiple keys) AND preserve mocked `_client`
        key_sequence: list[str | None] = [None] if self._client is not None else list(self._ordered_keys())
        last_exc: Exception | None = None

        for active_key in key_sequence:
            client = self._client if active_key is None else self._get_client_for_key(active_key)
            tried: set[str] = set()
            idx = 0
            key_exhausted = False

            while idx < len(candidates) and not key_exhausted:
                model_name = candidates[idx]
                idx += 1
                if model_name in tried:
                    continue
                tried.add(model_name)

                # Disable hidden thinking scratchpad on Flash models so they respond 5x faster
                # and never waste output token budget before closing structured JSON objects.
                # Gemma models on Gemini API do not support system_instruction or response_mime_type.
                per_model_kwargs = dict(base_config_kwargs)
                model_contents = list(contents)
                if "gemma" in model_name.lower():
                    per_model_kwargs.pop("system_instruction", None)
                    per_model_kwargs.pop("response_mime_type", None)
                    if system_instruction:
                        model_contents = [f"{system_instruction}\n\nRespond with valid JSON only." if response_mime_type == "application/json" else system_instruction, *model_contents]
                elif "flash" in model_name.lower() and hasattr(types, "ThinkingConfig"):
                    per_model_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                gen_config = types.GenerateContentConfig(**per_model_kwargs)

                for attempt in range(2):
                    try:
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=model_contents,
                            config=gen_config,
                        )
                        text = (getattr(resp, "text", None) or "").strip()
                        if not text:
                            raise RuntimeError(f"Gemini model '{model_name}' returned an empty response.")
                        self._last_used_model = model_name
                        self._last_error = None
                        return text, model_name
                    except Exception as exc:
                        last_exc = exc
                        self._last_error = str(exc)
                        if _is_model_not_found_error(exc):
                            logger.warning("Gemini model '%s' unavailable (%s); trying fallback model.", model_name, exc)
                            discovered = self._discover_available_flash_model(client)
                            if discovered and discovered not in tried and discovered not in candidates:
                                candidates.append(discovered)
                            break
                        if _is_transient_error(exc):
                            low_err = str(exc).lower()
                            is_daily_limit = "per day" in low_err or "limit: 0" in low_err
                            if active_key is not None and ("429" in low_err or "resource_exhausted" in low_err):
                                cooldown_s = 300.0 if is_daily_limit else 60.0
                                with self._lock:
                                    self._key_cooldown_until[active_key] = time.time() + cooldown_s
                                if is_daily_limit:
                                    key_exhausted = True
                                    break
                            if attempt == 0 and not is_daily_limit and len(key_sequence) == 1:
                                logger.warning("Gemini transient error on '%s' (%s); retrying in 2.5s...", model_name, exc)
                                time.sleep(2.5)
                                continue
                            break
                        logger.warning("Gemini call failed on '%s': %s", model_name, exc)
                        break

        raise RuntimeError(f"Gemini API request failed: {last_exc}") from last_exc

    def _upload_or_inline_part(self, file_path: Path):
        """Return `(media_part, remote_file_to_delete_or_none)` cleanly for any size media/image/PDF."""
        from google.genai import types

        mime = guess_mime_type(file_path)
        size = file_path.stat().st_size

        if size <= INLINE_MAX_BYTES:
            return types.Part.from_bytes(data=file_path.read_bytes(), mime_type=mime), None

        client = self._get_client()
        logger.info("Uploading %.1f MB media file '%s' via Gemini Files API...", size / (1024 * 1024), file_path.name)
        uploaded = client.files.upload(file=str(file_path), config={"mime_type": mime})

        # Wait briefly if video/audio requires server-side processing state -> ACTIVE
        deadline = time.time() + 180.0
        while getattr(uploaded, "state", None) and str(uploaded.state).upper().endswith("PROCESSING"):
            if time.time() > deadline:
                raise RuntimeError("Timed out waiting for Gemini Files API to process uploaded media.")
            time.sleep(2.0)
            uploaded = client.files.get(name=uploaded.name)

        return uploaded, uploaded

    def _cleanup_remote_file(self, uploaded_file) -> None:
        if uploaded_file is None:
            return
        try:
            name = getattr(uploaded_file, "name", None)
            if name:
                self._get_client().files.delete(name=name)
        except Exception as exc:
            logger.debug("Non-fatal Gemini remote file cleanup error: %s", exc)

    # ─── 1. Native Multimodal Structured JSON Generation (NotebookLM Reasoning Engine) ───
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        prefer_pro: bool = False,
        max_output_tokens: int = 8192,
    ) -> tuple[dict | list | None, str]:
        use_pro = prefer_pro and self.settings.gemini_use_pro_for_complex
        raw_text, model_name = self._call_with_fallback(
            contents=[user_prompt],
            system_instruction=system_prompt,
            preferred_model=self.settings.gemini_model,
            prefer_pro=use_pro,
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=max_output_tokens,
        )
        return _parse_json_lenient(raw_text), model_name

    # ─── 2. Native Multimodal Audio/Video Speech-to-Text (Egyptian Arabic + Code-Switching + 99+ Languages) ───
    def transcribe_audio_file(
        self,
        file_path: Path,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
        progress_cb: Callable[[int, str, str | None, float | None, int, int | None], None] | None = None,
    ) -> TranscribeResult:
        started = time.perf_counter()
        duration_secs = _probe_media_duration_seconds(file_path)
        speaker_clean = (speaker or "المعلم").strip() or "المعلم"
        norm_lang = (language or "").strip().lower()
        if norm_lang in ("", "auto", "detect", "any"):
            norm_lang = ""

        if progress_cb:
            progress_cb(18, "loading_model", norm_lang or None, None, 0, duration_secs or None)

        media_part, remote_file = self._upload_or_inline_part(file_path)
        try:
            if progress_cb:
                progress_cb(42, "transcribing", norm_lang or None, None, 0, duration_secs or None)

            lang_instruction = (
                f"The spoken language hint is '{norm_lang}', though embedded English technical terms MUST stay in exact Latin script."
                if norm_lang
                else "Auto-detect the primary spoken language (Arabic / Egyptian Arabic / English / French / etc.)."
            )
            ctx_instruction = (
                f"Lecture domain context (use ONLY to spell specialized academic terms accurately): {context.strip()[:350]}"
                if context and context.strip()
                else ""
            )

            system_instruction = (
                "You are an ultra-accurate multilingual educational transcription engine (NotebookLM quality). "
                "Listen carefully to EVERY SINGLE WORD spoken in the recording and produce a complete, faithful, "
                "cleanly punctuated, timestamped transcript.\n"
                "CRITICAL RULES:\n"
                "1. For Arabic and Egyptian Arabic speech: write crystal-clear, grammatically accurate Arabic spelling "
                "(proper hamza, ta-marbuta, natural punctuation ، . ؟ :) while preserving the teacher's exact words and meaning.\n"
                "2. Whenever the speaker uses English technical, scientific, medical, or programming terms inside Arabic "
                "(e.g., ATP, DNA, NADPH, Python, React, Machine Learning, Supervised Learning, Newton, Voltage, API), "
                "write those terms accurately in authentic Latin script — NEVER mangle them into broken Arabic phonetics.\n"
                "3. Do NOT summarize, skip, or invent anything — transcribe ALL spoken content faithfully.\n"
                "4. Split the transcript into clean, readable study paragraphs (each ~15 to 35 seconds or on topic shifts) "
                "with accurate chronological timestamps [MM:SS].\n"
                "5. Output STRICTLY VALID JSON matching the requested schema."
            )

            user_prompt = (
                f"{lang_instruction}\n"
                f"{ctx_instruction}\n"
                f"Media duration: ~{duration_secs} seconds.\n\n"
                "Return STRICTLY VALID JSON with this exact structure:\n"
                "{\n"
                '  "detected_language": "ar",\n'
                '  "detected_language_name_ar": "العربية (مصري + EN)",\n'
                '  "detected_language_name_en": "Arabic (Egyptian + EN)",\n'
                '  "language_probability": 0.99,\n'
                '  "segments": [\n'
                "    {\n"
                '      "start_seconds": 0,\n'
                '      "end_seconds": 22,\n'
                '      "timestamp": "00:00",\n'
                '      "text": "<Complete accurate verbatim transcript for this time span>"\n'
                "    }\n"
                "  ]\n"
                "}\n"
                "Ensure timestamps are strictly ascending, accurate to the audio, and every spoken sentence is transcribed."
            )

            raw_text, used_model = self._call_with_fallback(
                contents=[media_part, user_prompt],
                system_instruction=system_instruction,
                preferred_model=self.settings.gemini_stt_model,
                prefer_pro=False,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=self.settings.gemini_max_output_tokens,
            )

            if progress_cb:
                progress_cb(90, "post_processing", norm_lang or None, None, 0, duration_secs or None)

            payload = _parse_json_lenient(raw_text)
            if not isinstance(payload, dict):
                raise RuntimeError("Gemini transcription returned malformed JSON.")

            det_lang = str(payload.get("detected_language") or norm_lang or "ar").strip().lower()[:10]
            det_ar = str(payload.get("detected_language_name_ar") or ("العربية (مصري + EN)" if det_lang == "ar" else det_lang.upper())).strip()
            det_en = str(payload.get("detected_language_name_en") or ("Arabic (Egyptian + EN)" if det_lang == "ar" else det_lang.upper())).strip()
            try:
                lang_prob = max(0.0, min(1.0, float(payload.get("language_probability", 0.98))))
            except (TypeError, ValueError):
                lang_prob = 0.98

            raw_segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []
            segments: list[TranscriptSegment] = []
            last_start = 0

            for idx, item in enumerate(raw_segments):
                if not isinstance(item, dict):
                    continue
                text = MULTISPACE_RE.sub(" ", str(item.get("text") or "")).strip()
                if not text:
                    continue
                raw_start = item.get("start_seconds") if item.get("start_seconds") is not None else item.get("timestamp")
                start_s = _parse_ts_seconds(raw_start, fallback=last_start if idx == 0 else last_start + 18)
                if duration_secs > 0:
                    start_s = min(start_s, max(0, duration_secs - 1))
                start_s = max(last_start, start_s)

                raw_end = item.get("end_seconds")
                end_s = _parse_ts_seconds(raw_end, fallback=start_s + 20)
                if duration_secs > 0:
                    end_s = min(end_s, duration_secs)
                end_s = max(start_s, end_s)
                last_start = start_s

                segments.append(
                    TranscriptSegment(
                        start_seconds=start_s,
                        end_seconds=end_s,
                        start_exact=float(start_s),
                        end_exact=float(end_s),
                        timestamp=_format_ts(start_s),
                        speaker=speaker_clean,
                        text=text,
                        language=det_lang,
                    )
                )

            if not segments:
                raise RuntimeError("No clear speech detected in the uploaded media.")

            final_dur = max(duration_secs, max((s.end_seconds for s in segments), default=0))
            full_text = "\n\n".join(s.text for s in segments).strip()
            elapsed = round(time.perf_counter() - started, 2)

            return TranscribeResult(
                model=f"Gemini ({used_model})",
                device="cloud",
                compute_type="multimodal",
                detected_language=det_lang,
                detected_language_name_ar=det_ar,
                detected_language_name_en=det_en,
                language_probability=round(lang_prob, 4),
                duration_seconds=final_dur,
                processing_seconds=elapsed,
                full_text=full_text,
                segments=segments,
            )
        finally:
            self._cleanup_remote_file(remote_file)

    # ─── 3. Native Vision OCR for Whiteboard Photos, Handwritten Notes, Slides & Scanned PDFs ───
    def extract_visual_text(self, file_path: Path) -> str:
        """Read Arabic/English text, equations, handwriting, and diagram labels via Gemini Vision."""
        media_part, remote_file = self._upload_or_inline_part(file_path)
        try:
            system_instruction = (
                "You are an expert educational Vision OCR engine (Google NotebookLM quality). "
                "Your specialty is reading Arabic and English handwritten student notebooks, classroom whiteboards, "
                "printed slides, chemical/math equations, and branched diagrams with near-100% accuracy.\n"
                "CRITICAL FILTERING RULES:\n"
                "1. COMPLETELY IGNORE non-educational UI chrome: phone status bars (clocks like 1:52, battery percentages like 70%, "
                "signal/Wi-Fi icons), gallery/carousel counters (like 17/2 or page dots), Android/iOS navigation buttons, "
                "volume/close icons, decorative stickers (butterflies/emojis), and empty printed notebook labels ('Subject:', 'Date:').\n"
                "2. Read cursive Arabic handwriting carefully using subject-matter context (Chemistry, Biology, Physics, Math, etc.) "
                "so every word is grammatically and scientifically accurate.\n"
                "3. Preserve exact chemical formulas, ions, charges, and symbols verbatim (e.g., C, H, COOH, NH2, OH, M+, X-, ATP, C6H12O6) "
                "and preserve arrow relationships (e.g., COOH → حمض، M+ → موجب / قاعدي / كاتيون)."
            )
            prompt = (
                "Extract ALL educational study content from this image or document in clean, structured top-to-bottom reading order.\n"
                "Formatting rules:\n"
                "- Put the main highlighted/top educational heading first on line 1.\n"
                "- Preserve every sub-heading, comparison column, question ('علل: ...') + answer, bullet point, formula, and branched diagram.\n"
                "- For branched diagrams or arrows (e.g., X → A, B, C), list the parent label followed by each branch clearly.\n"
                "- NEVER include phone status bars (time, battery, 17/2), navigation icons, stickers, or meta-commentary.\n"
                "- Return ONLY the clean extracted study text."
            )
            text, _ = self._call_with_fallback(
                contents=[media_part, prompt],
                system_instruction=system_instruction,
                preferred_model=self.settings.gemini_stt_model,
                prefer_pro=False,
                response_mime_type=None,
                temperature=0.1,
                max_output_tokens=4096,
            )
            return text.strip()
        finally:
            self._cleanup_remote_file(remote_file)


_gemini_singleton: GeminiMultimodalClient | None = None
_gemini_lock = threading.Lock()


def get_gemini_client() -> GeminiMultimodalClient:
    global _gemini_singleton
    if _gemini_singleton is None:
        with _gemini_lock:
            if _gemini_singleton is None:
                _gemini_singleton = GeminiMultimodalClient(get_settings())
    return _gemini_singleton
