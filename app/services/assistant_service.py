"""Motafawweq Voice & Action AI Assistant Service.

Powers:
1. Conversational Tool-Calling Planner (Egyptian Arabic, MSA & English) routed through
   the existing $0 CloudAiRouter (Gemini -> Groq -> OpenRouter -> Cerebras -> NVIDIA NIM).
2. Fast Voice-Command Speech-to-Text (Groq Whisper-Large-v3-Turbo LPU -> Gemini Native Audio -> Local STT).
3. Natural Neural Text-to-Speech via Microsoft Edge Neural Voices (`ar-EG-SalmaNeural`,
   `ar-EG-ShakirNeural`, `en-US-AriaNeural`, `en-US-GuyNeural`) — 100% free with in-memory LRU caching.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.schemas.assistant import (
    AssistantPlanRequest,
    AssistantPlanResponse,
    AssistantPlannedAction,
    AssistantTranscribeResponse,
)
from app.services.cloud_router import get_cloud_router
from app.services.stt_service import get_stt_engine

logger = logging.getLogger(__name__)

VOICE_DOMAIN_PROMPT = (
    "منصة متفوّق التعليمية: أنشئ مقرر، كورس، حصة، مجموعة دراسية، امتحان، واجب، "
    "إعلان، طلاب، سنتر، قاعة، فرع، جدول، جلسة مذاكرة، الصف الثالث الثانوي، "
    "أحياء، فيزياء، كيمياء، رياضيات، لغة عربية، لغة إنجليزية، متفوّق."
)

VOICE_PRESETS: dict[tuple[str, str], str] = {
    ("ar", "female"): "ar-EG-SalmaNeural",
    ("ar", "male"): "ar-EG-ShakirNeural",
    ("en", "female"): "en-US-AriaNeural",
    ("en", "male"): "en-US-GuyNeural",
}

ALLOWED_VOICES: set[str] = {
    "ar-EG-SalmaNeural",
    "ar-EG-ShakirNeural",
    "ar-SA-ZariyahNeural",
    "ar-SA-HamedNeural",
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
}

CONFIRM_WORDS = {
    "نعم",
    "أيوه",
    "ايوه",
    "أيوة",
    "ايوة",
    "آه",
    "اه",
    "أكيد",
    "اكيد",
    "موافق",
    "تمام",
    "نفذ",
    "تأكيد",
    "تاكيد",
    "أكد",
    "اكد",
    "ماشي",
    "ماشى",
    "yes",
    "yeah",
    "yep",
    "confirm",
    "ok",
    "okay",
    "proceed",
    "do it",
    "go ahead",
}

CANCEL_WORDS = {
    "لا",
    "لأ",
    "لاء",
    "الغي",
    "إلغاء",
    "الغاء",
    "بلاش",
    "تراجع",
    "كفاية",
    "وقف",
    "مش عايز",
    "no",
    "nope",
    "cancel",
    "stop",
    "abort",
    "nevermind",
    "never mind",
}

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
MARKDOWN_RE = re.compile(r"(\*\*|__|\*|_|`|#{1,6}\s*|~~|> )")
URL_RE = re.compile(r"https?://\S+")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "\uFE0F"
    "]+",
    flags=re.UNICODE,
)
MULTISPACE_RE = re.compile(r"\s+")
RATE_RE = re.compile(r"^[+-]?\d{1,2}%$")


class _TtsAudioCache:
    """Thread-safe bounded LRU cache for synthesized TTS MP3 bytes."""

    def __init__(self, max_entries: int = 128, ttl_seconds: int = 1800) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, bytes]] = OrderedDict()

    def get(self, key: str) -> bytes | None:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, data = item
            if expires_at < now:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return data

    def set(self, key: str, data: bytes) -> None:
        expires_at = time.time() + self._ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, data)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)


_tts_cache = _TtsAudioCache()


def clean_text_for_speech(text: str, max_chars: int = 750) -> str:
    """Strip markdown, links, and emojis so neural TTS sounds crisp and natural."""
    cleaned = URL_RE.sub("", text or "")
    cleaned = MARKDOWN_RE.sub(" ", cleaned)
    cleaned = EMOJI_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("•", "، ").replace("|", "، ").replace("—", "، ")
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    trimmed = cleaned[:max_chars]
    for sep in ("؟", "!", ".", "،", " "):
        pos = trimmed.rfind(sep)
        if pos >= int(max_chars * 0.55):
            return trimmed[: pos + 1].strip()
    return trimmed.strip()


def resolve_tts_voice(text: str, language: str = "ar", voice_gender: str = "female", explicit_voice: str | None = None) -> str:
    if explicit_voice and explicit_voice.strip() in ALLOWED_VOICES:
        return explicit_voice.strip()
    # Auto-match voice to the script actually present in the text so Arabic never gets spoken by an English voice
    detected_lang = "ar" if ARABIC_CHAR_RE.search(text or "") else ("en" if language == "en" else "ar")
    gender = "male" if voice_gender == "male" else "female"
    return VOICE_PRESETS.get((detected_lang, gender), "ar-EG-SalmaNeural")


def _normalize_confirm_phrase(text: str) -> str:
    s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", (text or "").strip().lower())
    return MULTISPACE_RE.sub(" ", s).strip()


def _detect_instant_confirmation(message: str) -> str | None:
    norm = _normalize_confirm_phrase(message)
    if not norm or len(norm) > 28:
        return None
    if norm in CONFIRM_WORDS:
        return "confirm"
    if norm in CANCEL_WORDS:
        return "cancel"
    return None


def _build_system_prompt(req: AssistantPlanRequest) -> str:
    is_ar = req.language != "en"
    tools_json = json.dumps(
        [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "requires_confirmation": t.requires_confirmation,
            }
            for t in req.tools
        ],
        ensure_ascii=False,
    )
    user_ctx_json = json.dumps(req.user_context, ensure_ascii=False)
    pending_json = (
        json.dumps(req.pending_confirmation.model_dump(), ensure_ascii=False)
        if req.pending_confirmation
        else "null"
    )

    if is_ar:
        tone_instructions = (
            "تحدث باللهجة المصرية الودودة الواضحة أو العربية البسيطة (بصيغة مخاطبة طبيعية محترمة كمساعد شخصي ذكي داخل منصة متفوّق). "
            "اجعل ردك مختصراً، مباشراً، وسلساً عند النطق بالصوت (جملة إلى ثلاث جمل كحد أقصى في spoken_reply)."
        )
    else:
        tone_instructions = (
            "Respond in friendly, crisp, natural English suitable for being spoken aloud. "
            "Keep spoken_reply concise (1 to 3 short sentences)."
        )

    return (
        "You are 'مساعد متفوّق الذكي' (Motafawweq Smart Voice Assistant), an action-executing AI agent embedded inside the Motafawweq EdTech LMS platform.\n"
        f"{tone_instructions}\n\n"
        "YOUR CAPABILITIES & STRICT RULES:\n"
        "1. You DO real actions on the platform by emitting tool calls in the `actions` array — ONLY using tools from AVAILABLE_TOOLS below.\n"
        "2. NEVER invent a tool name not present in AVAILABLE_TOOLS. Never claim you executed a database write unless you actually emit the tool call in `actions`.\n"
        "3. Understand Egyptian Arabic, MSA, and English seamlessly (e.g., 'اعملي مقرر فيزياء تالتة ثانوي ب 200 جنيه' -> emit `teacher_create_course` immediately with title_ar, subject_ar, grade_ar, stage_id='sec', price_egp=200).\n"
        "4. BE PROACTIVE WITH SMART DEFAULTS ON CREATIVE COMMANDS: If a teacher says 'أنشئ مقرر أحياء' or 'اعملي مقرر فيزياء تالتة ثانوي', DO NOT ask redundant follow-up questions — infer clean Arabic title_ar, subject_ar, grade_ar (default from context or 'الصف الثالث الثانوي'), stage_id ('prim'/'prep'/'sec'/'uni'), price_egp (0 if not stated), and emit the tool call IMMEDIATELY!\n"
        "5. ONLY ask a quick clarifying question (with `actions: []`) if the essential target is completely missing (e.g., user just says 'أنشئ مقرر' with zero subject or title mentioned at all).\n"
        "6. USE LIVE_SNAPSHOT IDs: When the user refers to an existing course, group, branch, room, or child by name (e.g., 'امسح مقرر الفيزياء' or 'ابعت إعلان لمجموعة السبت'), match it to the exact `uuid` or `id` in USER_CONTEXT.live_snapshot.\n"
        "7. DESTRUCTIVE / FINANCIAL CONFIRMATION: If a tool has `requires_confirmation: true`, still emit that tool call in `actions` — the platform backend will safely pause and ask the user for confirmation before running it. In `reply` & `spoken_reply`, briefly say you prepared the action and are asking for confirmation.\n"
        "8. PENDING CONFIRMATION HANDLING: If PENDING_CONFIRMATION is not null and the user agrees ('آه', 'أيوه', 'نعم', 'تمام', 'نفذ', 'yes', 'confirm'), set `confirmation_decision` to `\"confirm\"` and `actions` to `[]`. If they decline ('لأ', 'إلغاء', 'بلاش', 'no', 'cancel'), set `confirmation_decision` to `\"cancel\"` and `actions` to `[]`. If they give a brand-new unrelated command, set `confirmation_decision` to `\"none\"` and handle the new command.\n"
        "9. NAVIGATION + ACTION: When creating an entity (like a course or group), you may emit ONLY the creation tool (the backend automatically provides a jump link and refreshes the view), unless the user explicitly says 'افتح صفحة ...' -> emit `navigate_to`.\n"
        "10. For simple status/count questions answered directly by USER_CONTEXT.live_snapshot, answer immediately and warmly without unnecessary tool calls, OR call the matching read tool for full fresh details.\n\n"
        f"USER_CONTEXT:\n{user_ctx_json}\n\n"
        f"PENDING_CONFIRMATION:\n{pending_json}\n\n"
        f"AVAILABLE_TOOLS:\n{tools_json}\n\n"
        "OUTPUT FORMAT — Return ONLY valid JSON matching this exact schema (no markdown fences, no extra prose):\n"
        "{\n"
        '  "reply": "Full friendly response to display in chat",\n'
        '  "spoken_reply": "Short, natural, emoji-free spoken response for TTS",\n'
        '  "confirmation_decision": "none" | "confirm" | "cancel",\n'
        '  "actions": [ { "tool": "tool_name", "arguments": { ... } } ],\n'
        '  "suggestions": ["Quick follow-up 1", "Quick follow-up 2"]\n'
        "}\n"
    )


def _build_user_prompt(req: AssistantPlanRequest) -> str:
    lines: list[str] = []
    if req.history:
        lines.append("Recent conversation:")
        for item in req.history[-10:]:
            speaker = "User" if item.role == "user" else "Assistant"
            lines.append(f"{speaker}: {item.content.strip()}")
        lines.append("")
    lines.append(f"Current user utterance ({req.language}): {req.message.strip()}")
    lines.append("Return ONLY the JSON response object.")
    return "\n".join(lines)


def _rule_based_fallback(req: AssistantPlanRequest) -> AssistantPlanResponse:
    """Resilient local fallback if all cloud LLM providers are unreachable/unconfigured."""
    msg = req.message.strip()
    low = msg.lower()
    is_ar = req.language != "en"
    allowed_names = {t.name for t in req.tools}

    # Instant confirmation fallback
    if req.pending_confirmation:
        dec = _detect_instant_confirmation(msg)
        if dec == "confirm":
            txt = "تمام، جاري تنفيذ العملية الآن." if is_ar else "Confirmed, executing now."
            return AssistantPlanResponse(
                reply=txt,
                spoken_reply=txt,
                confirmation_decision="confirm",
                model="rule-fallback",
                provider="local",
            )
        if dec == "cancel":
            txt = "تم إلغاء العملية." if is_ar else "Action cancelled."
            return AssistantPlanResponse(
                reply=txt,
                spoken_reply=txt,
                confirmation_decision="cancel",
                model="rule-fallback",
                provider="local",
            )

    # Theme / Language fallback
    if "toggle_theme" in allowed_names and any(k in low for k in ("الوضع الليلي", "دارك", "الداكن", "الوضع النهاري", "الفاتح", "dark mode", "light mode")):
        mode = "dark" if any(k in low for k in ("ليل", "دارك", "داكن", "dark")) else "light"
        txt = ("حولت المنصة للوضع الداكن." if mode == "dark" else "حولت المنصة للوضع الفاتح.") if is_ar else f"Switched to {mode} mode."
        return AssistantPlanResponse(
            reply=txt,
            spoken_reply=txt,
            actions=[AssistantPlannedAction(tool="toggle_theme", arguments={"mode": mode})],
            model="rule-fallback",
            provider="local",
        )

    # Teacher create course fallback
    if "teacher_create_course" in allowed_names and any(k in low for k in ("مقرر", "كورس", "course")) and any(k in low for k in ("انشئ", "أنشئ", "انشاء", "إنشاء", "اعمل", "ضيف", "أضف", "جديد", "create", "new")):
        # Extract price if mentioned
        price = 0.0
        m_price = re.search(r"(\d+(?:\.\d+)?)\s*(?:جنيه|ج|egp)", low)
        if m_price:
            price = float(m_price.group(1))
        subject_map = {
            "أحياء": "الأحياء", "احياء": "الأحياء", "biology": "الأحياء",
            "فيزياء": "الفيزياء", "فزياء": "الفيزياء", "physics": "الفيزياء",
            "كيمياء": "الكيمياء", "كمياء": "الكيمياء", "chemistry": "الكيمياء",
            "رياضيات": "الرياضيات", "رياضة": "الرياضيات", "math": "الرياضيات",
            "عربي": "اللغة العربية", "عربى": "اللغة العربية", "arabic": "اللغة العربية",
            "إنجليزي": "اللغة الإنجليزية", "انجليزي": "اللغة الإنجليزية", "english": "اللغة الإنجليزية",
            "تاريخ": "التاريخ", "جغرافيا": "الجغرافيا", "فرنسي": "اللغة الفرنسية",
            "فلسفة": "الفلسفة", "علوم": "العلوم", "جيولوجيا": "الجيولوجيا",
        }
        subject = next((v for k, v in subject_map.items() if k in low), None)
        grade = "الصف الثالث الثانوي"
        stage_id = "sec"
        if any(k in low for k in ("أولى ثانوي", "اولى ثانوي", "الأول الثانوي", "الاول الثانوي")):
            grade = "الصف الأول الثانوي"
        elif any(k in low for k in ("تانية ثانوي", "ثانية ثانوي", "الثاني الثانوي")):
            grade = "الصف الثاني الثانوي"
        elif any(k in low for k in ("تالتة إعدادي", "تالته اعدادي", "ثالثة إعدادي", "الثالث الإعدادي")):
            grade, stage_id = "الصف الثالث الإعدادي", "prep"
        elif any(k in low for k in ("إعدادي", "اعدادي")):
            grade, stage_id = "الصف الأول الإعدادي", "prep"
        elif any(k in low for k in ("ابتدائي", "إبتدائي")):
            grade, stage_id = "الصف السادس الابتدائي", "prim"

        if subject:
            title_ar = f"مقرر {subject} — {grade}"
            txt = f"حاضر، بنشئلك {title_ar} حالاً." if is_ar else f"Creating course {title_ar} now."
            return AssistantPlanResponse(
                reply=txt,
                spoken_reply=txt,
                actions=[
                    AssistantPlannedAction(
                        tool="teacher_create_course",
                        arguments={
                            "title_ar": title_ar,
                            "subject_ar": subject,
                            "grade_ar": grade,
                            "stage_id": stage_id,
                            "price_egp": price,
                        },
                    )
                ],
                model="rule-fallback",
                provider="local",
            )

    # Generic fallback reply
    txt = (
        "خدمة الذكاء الاصطناعي مشغولة لحظياً، جرّب تعيد طلبك تاني بعد ثواني أو قولي افتح صفحة معينة في المنصة."
        if is_ar
        else "The AI model is momentarily busy. Please try again in a few seconds."
    )
    return AssistantPlanResponse(
        reply=txt,
        spoken_reply=txt,
        actions=[],
        model="rule-fallback",
        provider="local",
    )


def plan_assistant_turn(req: AssistantPlanRequest) -> AssistantPlanResponse:
    """Plan the next conversational turn and structured tool calls via CloudAiRouter."""
    is_ar = req.language != "en"

    # Zero-latency path for short unambiguous voice/text confirmations
    if req.pending_confirmation is not None:
        instant = _detect_instant_confirmation(req.message)
        if instant == "confirm":
            txt = "تمام، جاري تنفيذ العملية الآن." if is_ar else "Confirmed, executing now."
            return AssistantPlanResponse(
                reply=txt,
                spoken_reply=txt,
                actions=[],
                confirmation_decision="confirm",
                suggestions=[],
                model="instant-confirm",
                provider="local",
            )
        if instant == "cancel":
            txt = "حاضر، لغيت العملية ومفيش أي حاجة اتغيرت." if is_ar else "Cancelled. Nothing was changed."
            return AssistantPlanResponse(
                reply=txt,
                spoken_reply=txt,
                actions=[],
                confirmation_decision="cancel",
                suggestions=[],
                model="instant-confirm",
                provider="local",
            )

    router = get_cloud_router()
    allowed_tool_names = {t.name for t in req.tools}
    system_prompt = _build_system_prompt(req)
    user_prompt = _build_user_prompt(req)

    parsed: dict[str, Any] | list | None = None
    used_model = "unknown"
    used_provider = "unknown"

    if router.is_active:
        # Prefer ultra-fast Groq LPU (~300ms) first for interactive voice turns, then failover across CloudAiRouter
        groq_client = getattr(router, "groq", None)
        if groq_client is not None and getattr(groq_client, "is_configured", False):
            try:
                parsed, used_model = router.groq.generate_json(
                    system_prompt,
                    user_prompt,
                    max_output_tokens=1024,
                )
                if isinstance(parsed, dict):
                    used_model = f"Groq ({used_model})"
                    used_provider = "groq"
                else:
                    parsed = None
            except Exception as exc:
                logger.warning("Assistant fast Groq LPU failed (%s); failing over to CloudAiRouter.", exc)
                parsed = None

        if not isinstance(parsed, dict):
            try:
                parsed, used_model, used_provider = router.generate_json(
                    system_prompt,
                    user_prompt,
                    prefer_pro=False,
                    max_output_tokens=1024,
                )
            except Exception as exc:
                logger.warning("Assistant cloud planning failed: %s", exc)
                parsed = None

    if not isinstance(parsed, dict):
        return _rule_based_fallback(req)

    reply = str(parsed.get("reply") or "").strip()
    spoken_reply = str(parsed.get("spoken_reply") or "").strip()
    if not reply and spoken_reply:
        reply = spoken_reply
    if not spoken_reply:
        spoken_reply = clean_text_for_speech(reply)
    else:
        spoken_reply = clean_text_for_speech(spoken_reply)

    if not reply:
        reply = "تحت أمرك! أقدر أساعدك في إيه النهاردة؟" if is_ar else "How can I help you today?"
        spoken_reply = reply

    decision_raw = str(parsed.get("confirmation_decision") or "none").strip().lower()
    decision: str = decision_raw if decision_raw in ("none", "confirm", "cancel") else "none"
    if req.pending_confirmation is None:
        decision = "none"

    raw_actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
    validated_actions: list[AssistantPlannedAction] = []
    for item in raw_actions[:3]:
        if not isinstance(item, dict):
            continue
        t_name = str(item.get("tool") or "").strip()
        if not t_name or t_name not in allowed_tool_names:
            continue
        t_args = item.get("arguments")
        if not isinstance(t_args, dict):
            t_args = {}
        validated_actions.append(AssistantPlannedAction(tool=t_name, arguments=t_args))

    raw_suggestions = parsed.get("suggestions") if isinstance(parsed.get("suggestions"), list) else []
    suggestions = [
        str(s).strip()[:80]
        for s in raw_suggestions
        if isinstance(s, str) and s.strip()
    ][:3]

    return AssistantPlanResponse(
        reply=reply,
        spoken_reply=spoken_reply,
        actions=validated_actions,
        confirmation_decision=decision,  # type: ignore[arg-type]
        suggestions=suggestions,
        model=used_model,
        provider=used_provider,
    )


def transcribe_voice_command(file_path: Path, language: str | None = None) -> AssistantTranscribeResponse:
    """Fast synchronous STT for short voice assistant commands (prefers Groq Whisper LPU -> Gemini -> Local)."""
    started = time.perf_counter()
    router = get_cloud_router()
    settings = get_settings()
    norm_lang = (language or "ar").strip().lower()
    if norm_lang not in ("ar", "en", "auto"):
        norm_lang = "ar"
    stt_lang = None if norm_lang == "auto" else norm_lang

    last_exc: Exception | None = None

    # For interactive voice commands, Groq Whisper-Large-v3-Turbo LPU (~300-600ms) is fastest,
    # while Gemini Native Audio is ultra-accurate for Egyptian dialect — try Groq first if configured, then Gemini!
    if router.is_active:
        configured = router.configured_providers()
        stt_order: list[str] = []
        if "groq" in configured:
            stt_order.append("groq")
        if "gemini" in configured:
            stt_order.append("gemini")

        for provider in stt_order:
            try:
                if provider == "groq":
                    res = router.groq.transcribe_audio_file(
                        file_path,
                        language=stt_lang,
                        speaker="المستخدم",
                        context=VOICE_DOMAIN_PROMPT,
                    )
                else:
                    res = router.gemini.transcribe_audio_file(
                        file_path,
                        language=stt_lang,
                        speaker="المستخدم",
                        context=VOICE_DOMAIN_PROMPT,
                    )
                text = MULTISPACE_RE.sub(" ", (res.full_text or "").strip())
                if text:
                    return AssistantTranscribeResponse(
                        text=text,
                        language=res.detected_language or (stt_lang or "ar"),
                        model=res.model,
                        duration_seconds=res.duration_seconds,
                        processing_seconds=round(time.perf_counter() - started, 2),
                    )
            except Exception as exc:
                last_exc = exc
                logger.warning("Assistant fast STT via '%s' failed: %s", provider, exc)

    # Local offline fallback if enabled
    if settings.gemini_allow_local_fallback:
        try:
            engine = get_stt_engine()
            res = engine.transcribe_file(
                file_path,
                language=stt_lang,
                speaker="المستخدم",
                context=VOICE_DOMAIN_PROMPT,
            )
            text = MULTISPACE_RE.sub(" ", (res.full_text or "").strip())
            if text:
                return AssistantTranscribeResponse(
                    text=text,
                    language=res.detected_language or (stt_lang or "ar"),
                    model=res.model,
                    duration_seconds=res.duration_seconds,
                    processing_seconds=round(time.perf_counter() - started, 2),
                )
        except Exception as exc:
            last_exc = exc
            logger.warning("Assistant local STT fallback failed: %s", exc)

    raise RuntimeError(f"Could not transcribe voice command: {last_exc or 'no speech detected'}")


async def synthesize_speech_bytes(
    *,
    text: str,
    language: str = "ar",
    voice_gender: str = "female",
    voice: str | None = None,
    rate: str = "+4%",
) -> tuple[bytes, str]:
    """Generate natural Egyptian Arabic / English neural speech MP3 via edge-tts ($0)."""
    clean = clean_text_for_speech(text)
    if not clean:
        raise ValueError("Text to synthesize is empty after cleaning.")

    resolved_voice = resolve_tts_voice(clean, language=language, voice_gender=voice_gender, explicit_voice=voice)
    safe_rate = rate.strip() if RATE_RE.match((rate or "").strip()) else "+4%"

    cache_key = hashlib.sha256(f"{resolved_voice}|{safe_rate}|{clean}".encode("utf-8")).hexdigest()
    cached = _tts_cache.get(cache_key)
    if cached is not None:
        return cached, resolved_voice

    import edge_tts

    communicate = edge_tts.Communicate(clean, resolved_voice, rate=safe_rate)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            data = chunk.get("data")
            if isinstance(data, (bytes, bytearray)) and data:
                chunks.append(bytes(data))

    audio_bytes = b"".join(chunks)
    if not audio_bytes:
        raise RuntimeError("Neural TTS returned empty audio stream.")

    _tts_cache.set(cache_key, audio_bytes)
    return audio_bytes, resolved_voice


LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContentConstrained"
)
LIVE_PRIMARY_MODEL = "models/gemini-3.1-flash-live-preview"
LIVE_FALLBACK_MODEL = "models/gemini-2.5-flash-native-audio-latest"


def create_gemini_live_ephemeral_token() -> dict[str, Any]:
    """Mint a single-use short-lived Gemini Live ephemeral token so the browser connects directly via WebSocket
    without ever exposing the server's GEMINI_API_KEY."""
    from datetime import datetime, timedelta, timezone
    from google import genai

    settings = get_settings()
    keys = settings.gemini_key_pool
    if not keys:
        raise RuntimeError("GEMINI_API_KEY is not configured in Motafawweq-ai/.env.")

    now = datetime.now(timezone.utc)
    expire_time = (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
    new_session_expire_time = (now + timedelta(minutes=2)).isoformat().replace("+00:00", "Z")

    last_exc: Exception | None = None
    for api_key in keys:
        try:
            client = genai.Client(api_key=api_key, http_options={"api_version": "v1alpha"})
            tok = client.auth_tokens.create(
                config={
                    "uses": 1,
                    "expire_time": expire_time,
                    "new_session_expire_time": new_session_expire_time,
                    "http_options": {"api_version": "v1alpha"},
                }
            )
            token_name = str(getattr(tok, "name", "") or "").strip()
            if not token_name:
                raise RuntimeError("Gemini returned an empty ephemeral token.")
            return {
                "token": token_name,
                "ws_url": LIVE_WS_URL,
                "model": LIVE_PRIMARY_MODEL,
                "fallback_model": LIVE_FALLBACK_MODEL,
                "expires_in_seconds": 1800,
            }
        except Exception as exc:
            last_exc = exc
            logger.warning("Gemini Live ephemeral token minting failed on key: %s", exc)

    raise RuntimeError(f"Failed to mint Gemini Live ephemeral token: {last_exc}") from last_exc

