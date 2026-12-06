"""Hybrid Dual-Engine Speech-to-Text service:

1. Arabic / Egyptian Dialect + Arabic<->English Code-Switching:
   `mohammedaly22/QwenCleo-ASR` (Qwen3-ASR-1.7B fine-tune — 19.85% WER vs 63.94% stock Whisper)
   paired with Silero VAD for accurate timestamps and bounded VRAM chunking.
2. Non-Arabic Languages (English, French, German, Spanish & 99+ languages):
   `faster-whisper` (`large-v3`, CTranslate2) with clean, non-destructive decoding.
3. VRAM-Safe Coordinator:
   Only one heavy model occupies GPU VRAM at a time (safe on 6 GB RTX 4050),
   with a 0-VRAM CPU lightweight language detector for automatic routing.
"""

from __future__ import annotations

import gc
import inspect
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from app.core.config import Settings, get_settings
from app.core.cuda_env import configure_runtime_paths, detect_compute_device
from app.core.gpu_manager import get_gpu_coordinator
from app.schemas.stt import SttJobStatusResponse, TranscribeResult, TranscriptSegment
from app.services.media_loader import decode_and_prepare_audio, download_embed_audio
from app.services.vad_chunker import (
    SAMPLE_RATE,
    extract_language_probe_audio,
    segment_speech_with_vad,
)

logger = logging.getLogger(__name__)

# Human-readable language catalog (Arabic + English labels) for Whisper's ISO 639-1 codes
LANGUAGE_NAMES: dict[str, tuple[str, str]] = {
    "ar": ("العربية", "Arabic"),
    "en": ("الإنجليزية", "English"),
    "fr": ("الفرنسية", "French"),
    "de": ("الألمانية", "German"),
    "es": ("الإسبانية", "Spanish"),
    "it": ("الإيطالية", "Italian"),
    "tr": ("التركية", "Turkish"),
    "ru": ("الروسية", "Russian"),
    "zh": ("الصينية", "Chinese"),
    "ja": ("اليابانية", "Japanese"),
    "ko": ("الكورية", "Korean"),
    "pt": ("البرتغالية", "Portuguese"),
    "nl": ("الهولندية", "Dutch"),
    "pl": ("البولندية", "Polish"),
    "sv": ("السويدية", "Swedish"),
    "hi": ("الهندية", "Hindi"),
    "ur": ("الأردية", "Urdu"),
    "fa": ("الفارسية", "Persian"),
    "id": ("الإندونيسية", "Indonesian"),
    "ms": ("الملايوية", "Malay"),
    "el": ("اليونانية", "Greek"),
    "he": ("العبرية", "Hebrew"),
    "uk": ("الأوكرانية", "Ukrainian"),
    "bn": ("البنغالية", "Bengali"),
    "ro": ("الرومانية", "Romanian"),
    "cs": ("التشيكية", "Czech"),
    "th": ("التايلاندية", "Thai"),
    "vi": ("الفيتنامية", "Vietnamese"),
    "unknown": ("غير محددة", "Unknown"),
}

# Known Whisper silence/outro hallucination artifacts (dropped only on standalone low-confidence segments)
KNOWN_HALLUCINATION_EXACT = {
    "اشتركوا في القناة",
    "اشترك في القناة",
    "لا تنسوا الاشتراك في القناة",
    "ترجمة نانسي قنقر",
    "ترجمة: نانسي قنقر",
    "شكراً للمشاهدة",
    "شكرا للمشاهدة",
    "شكراً على المشاهدة",
    "شكرا على المشاهدة",
    "thank you for watching.",
    "thank you for watching!",
    "thanks for watching.",
    "thanks for watching!",
    "subtitles by the amara.org community",
    "please subscribe to my channel.",
    "mbc.net",
}

SENTENCE_END_CHARS = (".", "!", "?", "؟", "؛", "…")
MULTISPACE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
ASR_TAG_RE = re.compile(r"<\|?/?[a-zA-Z0-9_\- ]+\|?>|language\s+[A-Za-z]+\s*<asr_text>", re.IGNORECASE)
REPEAT_PHRASE_RE = re.compile(r"(\b\w+(?:\s+\w+){0,3}\b)(?:[\s،,]+?\1){3,}", re.UNICODE | re.IGNORECASE)
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،؛؟.,:!])")
MISSING_SPACE_AFTER_AR_PUNCT_RE = re.compile(r"([،؛؟!])([^\s\d\"'\)])")

# Route to QwenCleo-ASR if Arabic is top OR Arabic probability >= threshold (for AR+EN code-switching)
ARABIC_CODE_SWITCH_PROB_THRESHOLD = 0.25


def format_timestamp(seconds: int) -> str:
    safe = max(0, int(seconds))
    hours, rem = divmod(safe, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_language_labels(code: str | None) -> tuple[str, str]:
    normalized = (code or "unknown").strip().lower()
    if normalized in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[normalized]
    upper = normalized.upper() if normalized else "UNKNOWN"
    return (upper, upper)


def clean_segment_text(raw_text: str, no_speech_prob: float = 0.0) -> str:
    """Normalize whitespace, strip stray ASR control tags, and guard against silence hallucinations."""
    text = ZERO_WIDTH_RE.sub("", raw_text or "")
    text = ASR_TAG_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    # Collapse extreme pathological repetition loops (4+ identical consecutive phrases)
    text = REPEAT_PHRASE_RE.sub(r"\1", text).strip()
    # Normalize punctuation spacing cleanly without altering spoken words
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = MISSING_SPACE_AFTER_AR_PUNCT_RE.sub(r"\1 \2", text).strip()

    lowered = text.lower().strip()
    if lowered in KNOWN_HALLUCINATION_EXACT and no_speech_prob >= 0.30:
        return ""

    if no_speech_prob >= 0.85 and len(text) <= 24:
        return ""

    return text


def should_route_to_arabic_engine(
    requested_language: str | None,
    detected_language: str | None,
    all_language_probs: list[tuple[str, float]] | None = None,
) -> bool:
    """Decide whether audio should be transcribed by QwenCleo-ASR (Arabic/Egyptian + EN code-switching)."""
    if requested_language:
        return requested_language.lower() == "ar"

    if (detected_language or "").lower() == "ar":
        return True

    if all_language_probs:
        for code, prob in all_language_probs:
            if str(code).lower() == "ar" and float(prob) >= ARABIC_CODE_SWITCH_PROB_THRESHOLD:
                return True

    return False


def merge_raw_segments(
    raw_segments: list[dict],
    speaker: str = "المعلم",
    default_language: str | None = None,
    target_duration_secs: float = 18.0,
    max_duration_secs: float = 28.0,
    max_chars: int = 360,
    pause_break_secs: float = 1.8,
) -> list[TranscriptSegment]:
    """Merge fine-grained utterances into clean, readable timestamped study paragraphs."""
    merged: list[TranscriptSegment] = []
    if not raw_segments:
        return merged

    buf_start = float(raw_segments[0]["start"])
    buf_end = float(raw_segments[0]["end"])
    buf_texts: list[str] = [raw_segments[0]["text"]]
    buf_lang: str | None = raw_segments[0].get("language") or default_language

    def flush() -> None:
        combined = " ".join(buf_texts).strip()
        if not combined:
            return
        start_sec = max(0, int(round(buf_start)))
        end_sec = max(start_sec, int(round(buf_end)))
        merged.append(
            TranscriptSegment(
                start_seconds=start_sec,
                end_seconds=end_sec,
                start_exact=round(buf_start, 2),
                end_exact=round(buf_end, 2),
                timestamp=format_timestamp(start_sec),
                speaker=speaker,
                text=combined,
                language=buf_lang,
            )
        )

    for seg in raw_segments[1:]:
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])
        seg_text = seg["text"]
        gap = max(0.0, seg_start - buf_end)
        current_duration = buf_end - buf_start
        projected_duration = seg_end - buf_start
        projected_chars = sum(len(t) for t in buf_texts) + len(seg_text) + len(buf_texts)
        ends_sentence = buf_texts[-1].endswith(SENTENCE_END_CHARS)

        should_split = (
            gap >= pause_break_secs
            or projected_duration >= max_duration_secs
            or projected_chars >= max_chars
            or (current_duration >= target_duration_secs and ends_sentence)
        )

        if should_split:
            flush()
            buf_start = seg_start
            buf_end = seg_end
            buf_texts = [seg_text]
            buf_lang = seg.get("language") or default_language
        else:
            buf_end = max(buf_end, seg_end)
            buf_texts.append(seg_text)

    flush()
    return merged


ProgressCallback = Callable[[int, str, str | None, float | None, int, int | None], None]


class HybridSttEngine:
    """VRAM-safe dual-engine STT coordinator (QwenCleo-ASR for Arabic/Egyptian+EN + Whisper large-v3)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        configure_runtime_paths(
            hf_home=self.settings.hf_home,
            temp_dir=self.settings.ai_temp_dir,
        )
        self._model_lock = threading.Lock()
        self._infer_lock = threading.Lock()

        # Only one heavy GPU model is resident in VRAM at a time
        self._active_gpu_engine: Literal["qwencleo", "whisper", None] = None
        self._qwencleo_model = None
        self._qwencleo_dtype: str = "bfloat16"
        self._whisper_model = None
        self._lang_detector = None

        self._device: str | None = None
        self._compute_type: str | None = None
        self._gpu_name: str | None = None
        self._supports_multilingual: bool = False
        self._load_error: str | None = None

        get_gpu_coordinator().register("stt", self._release_gpu_models)

    @property
    def is_loaded(self) -> bool:
        return self._qwencleo_model is not None or self._whisper_model is not None

    @property
    def active_engine(self) -> str | None:
        return self._active_gpu_engine

    @property
    def device(self) -> str:
        if self._device is None:
            dev, ctype, gpu = detect_compute_device(
                self.settings.stt_device,
                self.settings.stt_compute_type,
            )
            self._device, self._compute_type, self._gpu_name = dev, ctype, gpu
        return self._device

    @property
    def compute_type(self) -> str:
        _ = self.device
        if self._active_gpu_engine == "qwencleo":
            return self._qwencleo_dtype
        return self._compute_type or "int8"

    @property
    def gpu_name(self) -> str | None:
        _ = self.device
        return self._gpu_name

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _release_gpu_models(self) -> bool:
        """Unload resident GPU model and reclaim CUDA VRAM cleanly before loading another."""
        released = False
        if self._qwencleo_model is not None:
            del self._qwencleo_model
            self._qwencleo_model = None
            released = True
        if self._whisper_model is not None:
            del self._whisper_model
            self._whisper_model = None
            released = True
        self._active_gpu_engine = None

        if released:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
            get_gpu_coordinator().mark_released("stt")
        return released

    def _ensure_lang_detector(self):
        """Load tiny CPU-only faster-whisper model (0 MB VRAM) for ~0.25s language routing."""
        if self._lang_detector is not None:
            return self._lang_detector

        from faster_whisper import WhisperModel

        logger.info("Loading CPU language detector '%s' (0 MB VRAM)...", self.settings.stt_lang_detect_model)
        self._lang_detector = WhisperModel(
            self.settings.stt_lang_detect_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=min(4, self.settings.stt_cpu_threads),
            download_root=self.settings.hf_home,
        )
        return self._lang_detector

    def _ensure_qwencleo_loaded(self):
        """Load mohammedaly22/QwenCleo-ASR on GPU (bfloat16 or auto 8-bit if VRAM is tight)."""
        if self._qwencleo_model is not None:
            return self._qwencleo_model

        with self._model_lock:
            if self._qwencleo_model is not None:
                return self._qwencleo_model

            self._release_gpu_models()

            import torch
            from qwen_asr import Qwen3ASRModel

            configure_runtime_paths(
                hf_home=self.settings.hf_home,
                temp_dir=self.settings.ai_temp_dir,
            )

            started = time.perf_counter()
            use_cuda = self.settings.stt_device in ("auto", "cuda") and torch.cuda.is_available()
            load_kwargs: dict = {
                "max_inference_batch_size": 1,
                "max_new_tokens": 512,
            }

            if use_cuda:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_mib = free_bytes / (1024 * 1024)
                logger.info(
                    "Loading QwenCleo-ASR '%s' on CUDA (free VRAM: %.0f MiB)...",
                    self.settings.stt_arabic_model,
                    free_mib,
                )

                if free_mib >= 4300 and torch.cuda.is_bf16_supported():
                    load_kwargs["dtype"] = torch.bfloat16
                    load_kwargs["device_map"] = "cuda:0"
                    self._qwencleo_dtype = "bfloat16"
                elif free_mib >= 2400:
                    from transformers import BitsAndBytesConfig

                    logger.info("Using 8-bit quantization for QwenCleo-ASR to fit comfortably in VRAM.")
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                    load_kwargs["device_map"] = "cuda:0"
                    self._qwencleo_dtype = "int8"
                else:
                    load_kwargs["dtype"] = torch.float32
                    load_kwargs["device_map"] = "cpu"
                    self._qwencleo_dtype = "float32"
            else:
                load_kwargs["dtype"] = torch.float32
                load_kwargs["device_map"] = "cpu"
                self._qwencleo_dtype = "float32"

            try:
                model = Qwen3ASRModel.from_pretrained(self.settings.stt_arabic_model, **load_kwargs)
            except Exception as exc:
                if use_cuda and self._qwencleo_dtype == "bfloat16":
                    logger.warning("BF16 load failed (%s); retrying QwenCleo-ASR in 8-bit CUDA...", exc)
                    self._release_gpu_models()
                    from transformers import BitsAndBytesConfig

                    load_kwargs.pop("dtype", None)
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                    load_kwargs["device_map"] = "cuda:0"
                    self._qwencleo_dtype = "int8"
                    model = Qwen3ASRModel.from_pretrained(self.settings.stt_arabic_model, **load_kwargs)
                else:
                    self._load_error = str(exc)
                    raise

            self._qwencleo_model = model
            self._active_gpu_engine = "qwencleo"
            self._load_error = None
            get_gpu_coordinator().mark_active("stt")
            logger.info(
                "QwenCleo-ASR ready in %.2fs (dtype=%s, gpu=%s)",
                time.perf_counter() - started,
                self._qwencleo_dtype,
                self.gpu_name,
            )
            return self._qwencleo_model

    def _ensure_whisper_loaded(self):
        """Load faster-whisper large-v3 for non-Arabic languages (English, French, German, etc.)."""
        if self._whisper_model is not None:
            return self._whisper_model

        with self._model_lock:
            if self._whisper_model is not None:
                return self._whisper_model

            self._release_gpu_models()

            from faster_whisper import WhisperModel

            dev, ctype, gpu = detect_compute_device(
                self.settings.stt_device,
                self.settings.stt_compute_type,
            )
            self._device, self._compute_type, self._gpu_name = dev, ctype, gpu
            self._load_error = None

            logger.info(
                "Loading faster-whisper '%s' on device='%s' compute_type='%s'...",
                self.settings.stt_model,
                dev,
                ctype,
            )
            started = time.perf_counter()

            try:
                model = WhisperModel(
                    self.settings.stt_model,
                    device=dev,
                    compute_type=ctype,
                    cpu_threads=self.settings.stt_cpu_threads,
                    download_root=self.settings.hf_home,
                )
            except Exception as exc:
                if dev == "cuda":
                    logger.warning("CUDA Whisper load failed (%s); falling back to CPU int8.", exc)
                    dev, ctype = "cpu", "int8"
                    self._device, self._compute_type = dev, ctype
                    model = WhisperModel(
                        self.settings.stt_model,
                        device=dev,
                        compute_type=ctype,
                        cpu_threads=self.settings.stt_cpu_threads,
                        download_root=self.settings.hf_home,
                    )
                else:
                    self._load_error = str(exc)
                    raise

            sig_params = inspect.signature(model.transcribe).parameters
            self._supports_multilingual = "multilingual" in sig_params
            self._whisper_model = model
            self._active_gpu_engine = "whisper"
            get_gpu_coordinator().mark_active("stt")
            logger.info(
                "Whisper '%s' ready in %.2fs (device=%s, compute_type=%s)",
                self.settings.stt_model,
                time.perf_counter() - started,
                self._device,
                self._compute_type,
            )
            return self._whisper_model

    def ensure_loaded(self):
        """Startup warmup: preload QwenCleo-ASR (primary Egyptian/Arabic+EN engine) + CPU language detector."""
        try:
            self._ensure_lang_detector()
        except Exception as exc:
            logger.warning("Language detector warmup skipped: %s", exc)

        try:
            return self._ensure_qwencleo_loaded()
        except Exception as exc:
            logger.warning("QwenCleo-ASR unavailable (%s); falling back to Whisper large-v3.", exc)
            return self._ensure_whisper_loaded()

    def _detect_language(
        self,
        audio: np.ndarray,
        chunks,
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """Fast 0-VRAM language detection on the first ~28s of real VAD speech."""
        probe = extract_language_probe_audio(audio, chunks, max_probe_sec=28.0)
        detector = self._ensure_lang_detector()

        if hasattr(detector, "detect_language"):
            lang, prob, all_probs = detector.detect_language(probe)
            return str(lang or "ar").lower(), float(prob or 0.0), list(all_probs or [])

        # Fallback if an older faster-whisper lacks detect_language()
        _, info = detector.transcribe(probe, beam_size=1, best_of=1, vad_filter=False)
        lang = str(getattr(info, "language", "ar") or "ar").lower()
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        all_probs = list(getattr(info, "all_language_probs", None) or [(lang, prob)])
        return lang, prob, all_probs

    def _transcribe_with_qwencleo(
        self,
        chunks,
        total_dur: float,
        lang_prob: float,
        speaker: str,
        started: float,
        progress_cb: ProgressCallback | None,
        context: str | None = None,
    ) -> TranscribeResult:
        import torch

        if progress_cb:
            progress_cb(16, "loading_model", "ar", lang_prob, 0, int(round(total_dur)))

        model = self._ensure_qwencleo_loaded()
        total_chunks = max(1, len(chunks))
        base_context = (context or "").strip()[:280]
        rolling_tail = ""

        if progress_cb:
            progress_cb(22, "transcribing", "ar", lang_prob, 0, int(round(total_dur)))

        raw_segments: list[dict] = []
        with torch.inference_mode():
            for idx, ch in enumerate(chunks, start=1):
                chunk_ctx_parts = [p for p in (base_context, rolling_tail) if p]
                chunk_context = " | ".join(chunk_ctx_parts)[:380]

                try:
                    if chunk_context:
                        outputs = model.transcribe(
                            audio=(ch.audio, SAMPLE_RATE),
                            context=chunk_context,
                            language="Arabic",
                        )
                    else:
                        outputs = model.transcribe(
                            audio=(ch.audio, SAMPLE_RATE),
                            language="Arabic",
                        )
                except TypeError:
                    outputs = model.transcribe(
                        audio=(ch.audio, SAMPLE_RATE),
                        language="Arabic",
                    )

                text = ""
                if outputs:
                    item = outputs[0]
                    text = getattr(item, "text", str(item)) or ""

                cleaned = clean_segment_text(text, no_speech_prob=0.0)
                if cleaned:
                    rolling_tail = cleaned[-120:].strip()
                    raw_segments.append(
                        {
                            "start": ch.start_sec,
                            "end": ch.end_sec,
                            "text": cleaned,
                            "language": "ar",
                        }
                    )

                if progress_cb:
                    pct = min(93, 22 + int(round((idx / total_chunks) * 70)))
                    progress_cb(pct, "transcribing", "ar", lang_prob, len(raw_segments), int(round(total_dur)))

        if progress_cb:
            progress_cb(96, "post_processing", "ar", lang_prob, len(raw_segments), int(round(total_dur)))

        merged = merge_raw_segments(
            raw_segments,
            speaker=speaker,
            default_language="ar",
            target_duration_secs=18.0,
            max_duration_secs=28.0,
        )

        full_text = "\n\n".join(seg.text for seg in merged).strip()
        elapsed = round(time.perf_counter() - started, 2)

        return TranscribeResult(
            model="QwenCleo-ASR",
            device="cuda" if self._qwencleo_dtype != "float32" else "cpu",
            compute_type=self._qwencleo_dtype,
            detected_language="ar",
            detected_language_name_ar="العربية (مصري + EN)",
            detected_language_name_en="Arabic (Egyptian + EN)",
            language_probability=round(max(lang_prob, 0.90), 4),
            duration_seconds=int(round(total_dur)),
            processing_seconds=elapsed,
            full_text=full_text,
            segments=merged,
        )

    def _transcribe_with_whisper(
        self,
        audio: np.ndarray,
        total_dur: float,
        language: str | None,
        speaker: str,
        started: float,
        progress_cb: ProgressCallback | None,
        context: str | None = None,
    ) -> TranscribeResult:
        if progress_cb:
            progress_cb(16, "loading_model", language, None, 0, int(round(total_dur)))

        model = self._ensure_whisper_loaded()

        # NOTE: Keep repetition_penalty=1.0 and no_repeat_ngram_size=0 so BPE subwords are never mangled
        transcribe_kwargs: dict = {
            "language": language,
            "task": "transcribe",
            "beam_size": self.settings.stt_beam_size,
            "best_of": self.settings.stt_beam_size,
            "patience": 1.0,
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
            "condition_on_previous_text": False,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
            "vad_filter": self.settings.stt_vad_filter,
            "vad_parameters": {
                "threshold": 0.45,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 250,
            },
            "hallucination_silence_threshold": 2.0,
        }

        if context and context.strip():
            transcribe_kwargs["initial_prompt"] = context.strip()[:220]

        if language is None:
            transcribe_kwargs["language_detection_segments"] = 3
            if self.settings.stt_multilingual and self._supports_multilingual:
                transcribe_kwargs["multilingual"] = True

        segments_iter, info = model.transcribe(audio, **transcribe_kwargs)

        detected_lang = (getattr(info, "language", None) or language or "unknown").lower()
        lang_prob = round(float(getattr(info, "language_probability", 1.0 if language else 0.0)), 4)
        dur = max(float(getattr(info, "duration", total_dur) or total_dur), 0.1)

        if progress_cb:
            progress_cb(22, "transcribing", detected_lang, lang_prob, 0, int(round(dur)))

        raw_segments: list[dict] = []
        for seg in segments_iter:
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            cleaned = clean_segment_text(getattr(seg, "text", ""), no_speech_prob=no_speech)
            if not cleaned:
                continue

            raw_segments.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": cleaned,
                    "language": detected_lang,
                }
            )

            if progress_cb:
                ratio = min(1.0, max(0.0, float(seg.end) / dur))
                pct = min(93, 22 + int(round(ratio * 70)))
                progress_cb(pct, "transcribing", detected_lang, lang_prob, len(raw_segments), int(round(dur)))

        if progress_cb:
            progress_cb(96, "post_processing", detected_lang, lang_prob, len(raw_segments), int(round(dur)))

        merged = merge_raw_segments(
            raw_segments,
            speaker=speaker,
            default_language=detected_lang,
        )

        full_text = "\n\n".join(seg.text for seg in merged).strip()
        lang_ar, lang_en = get_language_labels(detected_lang)
        elapsed = round(time.perf_counter() - started, 2)

        return TranscribeResult(
            model=f"Whisper-{self.settings.stt_model}",
            device=self.device,
            compute_type=self._compute_type or "int8",
            detected_language=detected_lang,
            detected_language_name_ar=lang_ar,
            detected_language_name_en=lang_en,
            language_probability=lang_prob,
            duration_seconds=int(round(dur)),
            processing_seconds=elapsed,
            full_text=full_text,
            segments=merged,
        )

    def transcribe_waveform(
        self,
        audio: np.ndarray,
        audio_duration: float,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscribeResult:
        started = time.perf_counter()
        speaker_clean = speaker.strip() if speaker else "المعلم"
        normalized_lang = (language or "").strip().lower()
        if normalized_lang in ("", "auto", "detect", "any"):
            normalized_lang = None

        if progress_cb:
            progress_cb(12, "detecting_language", normalized_lang, None, 0, int(round(audio_duration)))

        chunks = segment_speech_with_vad(audio, sample_rate=SAMPLE_RATE)

        detected_lang: str | None = normalized_lang
        detected_prob: float = 1.0 if normalized_lang else 0.0
        all_probs: list[tuple[str, float]] = []

        if normalized_lang is None:
            try:
                detected_lang, detected_prob, all_probs = self._detect_language(audio, chunks)
                logger.info(
                    "Auto-detected language='%s' (prob=%.3f) | top3=%s",
                    detected_lang,
                    detected_prob,
                    [(c, round(p, 3)) for c, p in all_probs[:3]],
                )
            except Exception as exc:
                logger.warning("CPU language detection failed (%s); defaulting to Arabic engine.", exc)
                detected_lang, detected_prob = "ar", 0.90

        use_arabic_engine = should_route_to_arabic_engine(
            normalized_lang,
            detected_lang,
            all_probs,
        )

        # Serialize GPU inference cleanly across STT & LLM via GpuCoordinator (prevents CUDA OOM)
        with get_gpu_coordinator().acquire("stt"):
            with self._infer_lock:
                if use_arabic_engine:
                    try:
                        ar_prob = detected_prob if detected_lang == "ar" else max(
                            (float(p) for c, p in all_probs if str(c).lower() == "ar"),
                            default=0.90,
                        )
                        return self._transcribe_with_qwencleo(
                            chunks,
                            audio_duration,
                            ar_prob,
                            speaker_clean,
                            started,
                            progress_cb,
                            context=context,
                        )
                    except Exception as exc:
                        logger.exception("QwenCleo-ASR failed; falling back to Whisper large-v3: %s", exc)
                        return self._transcribe_with_whisper(
                            audio,
                            audio_duration,
                            "ar",
                            speaker_clean,
                            started,
                            progress_cb,
                            context=context,
                        )

                return self._transcribe_with_whisper(
                    audio,
                    audio_duration,
                    normalized_lang or detected_lang,
                    speaker_clean,
                    started,
                    progress_cb,
                    context=context,
                )

    def transcribe_file(
        self,
        file_path: Path,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscribeResult:
        # Cloud-First Free Router: Gemini Native Audio -> Groq Whisper-Large-v3-Turbo LPU -> Local QwenCleo/Whisper
        if self.settings.use_cloud:
            from app.services.cloud_router import CloudAiRouter, get_cloud_router

            router = (
                get_cloud_router()
                if self.settings is get_settings()
                else CloudAiRouter(self.settings)
            )
            stt_cloud_providers = [p for p in router.configured_providers() if p in ("gemini", "groq")]
            strict_cloud = self.settings.ai_provider in ("cloud", "gemini", "groq")
            if stt_cloud_providers:
                try:
                    from app.services.ai_cache import get_ai_cache, hash_file, hash_text_key

                    cache = get_ai_cache()
                    audio_key = hash_text_key(
                        hash_file(file_path),
                        (language or "auto").lower(),
                        speaker or "",
                        (context or "").strip()[:400],
                    )
                    cached_stt = cache.get("stt", audio_key)
                    if isinstance(cached_stt, dict):
                        if progress_cb:
                            progress_cb(98, "post_processing", cached_stt.get("detected_language"), None, len(cached_stt.get("segments") or []), cached_stt.get("duration_seconds"))
                        return TranscribeResult.model_validate(cached_stt)

                    if progress_cb:
                        progress_cb(10, "loading_model", language, None, 0, None)
                    res = router.transcribe_audio_file(
                        file_path,
                        language=language,
                        speaker=speaker,
                        context=context,
                        progress_cb=progress_cb,
                    )
                    est_tokens = max(500, res.duration_seconds * 35 + len(res.full_text) // 3)
                    cache.set("stt", audio_key, res.model_dump(mode="json"), estimated_tokens=est_tokens)
                    return res
                except Exception as exc:
                    if strict_cloud and not self.settings.gemini_allow_local_fallback:
                        raise
                    logger.warning(
                        "Free cloud STT router failed (%s); falling back to local QwenCleo/Whisper engine.",
                        exc,
                    )
            elif strict_cloud:
                raise RuntimeError(
                    f"AI_PROVIDER={self.settings.ai_provider} requires GEMINI_API_KEY or GROQ_API_KEY "
                    "in Motafawweq-ai/.env."
                )

        if progress_cb:
            progress_cb(8, "extracting_audio", None, None, 0, None)

        audio, duration = decode_and_prepare_audio(file_path)
        return self.transcribe_waveform(
            audio,
            duration,
            language=language,
            speaker=speaker,
            context=context,
            progress_cb=progress_cb,
        )


# Backwards-compatible alias
WhisperSttEngine = HybridSttEngine


@dataclass
class _JobState:
    job_id: str
    status: str = "queued"
    progress: int = 2
    stage: str = "queued"
    model: str | None = None
    detected_language: str | None = None
    language_probability: float | None = None
    duration_seconds: int | None = None
    segments_processed: int = 0
    error: str | None = None
    result: TranscribeResult | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_response(self) -> SttJobStatusResponse:
        if self.result is not None:
            lang_ar = self.result.detected_language_name_ar
            lang_en = self.result.detected_language_name_en
        elif self.detected_language:
            lang_ar, lang_en = get_language_labels(self.detected_language)
        else:
            lang_ar, lang_en = (None, None)

        return SttJobStatusResponse(
            job_id=self.job_id,
            status=self.status,  # type: ignore[arg-type]
            progress=self.progress,
            stage=self.stage,
            model=self.result.model if self.result else self.model,
            detected_language=self.detected_language,
            detected_language_name_ar=lang_ar,
            detected_language_name_en=lang_en,
            language_probability=self.language_probability,
            duration_seconds=self.duration_seconds,
            segments_processed=self.segments_processed,
            error=self.error,
            result=self.result,
        )


class SttJobManager:
    """Async background job runner with bounded threads, TTL eviction, and temp cleanup."""

    def __init__(self, engine: HybridSttEngine, settings: Settings | None = None) -> None:
        self.engine = engine
        self.settings = settings or get_settings()
        self._jobs: dict[str, _JobState] = {}
        self._lock = threading.Lock()
        workers = max(2, min(8, int(self.settings.ai_cloud_concurrency)))
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="motafawweq-stt")

    def _prune_expired(self) -> None:
        cutoff = time.time() - self.settings.ai_job_ttl_seconds
        with self._lock:
            expired = [
                jid
                for jid, state in self._jobs.items()
                if state.status in ("completed", "failed") and state.updated_at < cutoff
            ]
            for jid in expired:
                self._jobs.pop(jid, None)

    def _update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if not state:
                return
            for k, v in kwargs.items():
                setattr(state, k, v)
            state.updated_at = time.time()

    def _default_model_label(self) -> str:
        if self.settings.active_provider_name == "gemini":
            return f"Gemini ({self.settings.gemini_stt_model})"
        return "QwenCleo-ASR + Whisper"

    def submit_file_job(
        self,
        temp_file_path: Path,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
    ) -> SttJobStatusResponse:
        self._prune_expired()
        job_id = uuid.uuid4().hex
        state = _JobState(job_id=job_id, model=self._default_model_label())
        with self._lock:
            self._jobs[job_id] = state

        self._executor.submit(
            self._run_file_job,
            job_id,
            temp_file_path,
            language,
            speaker,
            context,
        )
        return state.to_response()

    def submit_url_job(
        self,
        url: str,
        *,
        language: str | None = None,
        speaker: str = "المعلم",
        context: str | None = None,
    ) -> SttJobStatusResponse:
        self._prune_expired()
        job_id = uuid.uuid4().hex
        state = _JobState(job_id=job_id, model=self._default_model_label())
        with self._lock:
            self._jobs[job_id] = state

        self._executor.submit(
            self._run_url_job,
            job_id,
            url,
            language,
            speaker,
            context,
        )
        return state.to_response()

    def get_job(self, job_id: str) -> SttJobStatusResponse | None:
        self._prune_expired()
        with self._lock:
            state = self._jobs.get(job_id)
            return state.to_response() if state else None

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _progress_callback(self, job_id: str) -> ProgressCallback:
        def _cb(
            progress: int,
            stage: str,
            detected_lang: str | None,
            lang_prob: float | None,
            segments_count: int,
            duration_seconds: int | None,
        ) -> None:
            patch: dict = {
                "status": "processing",
                "progress": max(1, min(99, progress)),
                "stage": stage,
                "segments_processed": segments_count,
            }
            if detected_lang:
                patch["detected_language"] = detected_lang
            if lang_prob is not None:
                patch["language_probability"] = lang_prob
            if duration_seconds is not None:
                patch["duration_seconds"] = duration_seconds
            self._update(job_id, **patch)

        return _cb

    def _run_file_job(
        self,
        job_id: str,
        temp_file_path: Path,
        language: str | None,
        speaker: str,
        context: str | None = None,
    ) -> None:
        try:
            self._update(job_id, status="processing", progress=5, stage="extracting_audio")
            result = self.engine.transcribe_file(
                temp_file_path,
                language=language,
                speaker=speaker,
                context=context,
                progress_cb=self._progress_callback(job_id),
            )
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                model=result.model,
                detected_language=result.detected_language,
                language_probability=result.language_probability,
                duration_seconds=result.duration_seconds,
                segments_processed=len(result.segments),
                result=result,
            )
        except Exception as exc:
            logger.exception("STT file job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc) or "Transcription failed unexpectedly.",
            )
        finally:
            try:
                temp_file_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _run_url_job(
        self,
        job_id: str,
        url: str,
        language: str | None,
        speaker: str,
        context: str | None = None,
    ) -> None:
        downloaded: Path | None = None
        try:
            self._update(job_id, status="processing", progress=4, stage="downloading_media")
            downloaded = download_embed_audio(
                url,
                Path(self.settings.ai_temp_dir),
                self.settings.max_upload_bytes,
            )
            result = self.engine.transcribe_file(
                downloaded,
                language=language,
                speaker=speaker,
                context=context,
                progress_cb=self._progress_callback(job_id),
            )
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                model=result.model,
                detected_language=result.detected_language,
                language_probability=result.language_probability,
                duration_seconds=result.duration_seconds,
                segments_processed=len(result.segments),
                result=result,
            )
        except Exception as exc:
            logger.exception("STT URL job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc) or "Remote video transcription failed.",
            )
        finally:
            if downloaded is not None:
                try:
                    downloaded.unlink(missing_ok=True)
                except OSError:
                    pass


_singleton_lock = threading.RLock()
_engine_singleton: HybridSttEngine | None = None
_job_manager_singleton: SttJobManager | None = None


def get_stt_engine() -> HybridSttEngine:
    global _engine_singleton
    if _engine_singleton is None:
        with _singleton_lock:
            if _engine_singleton is None:
                _engine_singleton = HybridSttEngine()
    return _engine_singleton


def get_stt_job_manager() -> SttJobManager:
    global _job_manager_singleton
    if _job_manager_singleton is None:
        with _singleton_lock:
            if _job_manager_singleton is None:
                _job_manager_singleton = SttJobManager(get_stt_engine())
    return _job_manager_singleton
