"""Local Bilingual EdTech Intelligence Engine (`unsloth/Qwen3-4B-Instruct-2507-bnb-4bit`, 4-bit NF4).

Powers:
1. Arabic ASR Proofreading (`polish_transcript`) — LLM generative error correction fixing Arabic phonetic typos,
   punctuation, and technical English terminology while strictly preserving timestamps and spoken meaning.
2. Full AI Lecture Tutor Explanation (`explanation`) — detailed, student-friendly section-by-section lecture
   teaching with examples, glossary of key terms, exam tips, and clickable timestamps.
3. Chapter Indexing (`chapters`) — chronological timestamped study chapters grounded in transcript segments.
4. NotebookLM Concept Graph (`concept_graph`) — deep hierarchical concept tree with timestamps & summaries.
5. Smart Practice Quiz (`quiz`) — exam-grade MCQs with 4 options, verified answer index, and scientific rationale.
6. Executive Lecture Summary (`summary`) & Student Weak-Area Coach (`student_coach`).

Coordinates GPU VRAM with `HybridSttEngine` through `GpuCoordinator` so 6 GB RTX 4050 GPUs
never experience CUDA Out-Of-Memory errors.
"""

from __future__ import annotations

import gc
import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.config import Settings, get_settings
from app.core.cuda_env import configure_runtime_paths
from app.core.gpu_manager import get_gpu_coordinator
from app.schemas.analysis import (
    AnalysisJobCreateRequest,
    AnalysisJobStatusResponse,
    AnalysisResult,
    AnalysisSegmentInput,
    AnalysisTaskName,
    ChapterItem,
    ConceptGraphNode,
    ExplanationLanguageMode,
    ExplanationSectionItem,
    KeyTermItem,
    LectureExplanation,
    QuizQuestionItem,
    StudentCoachReport,
    StudentMistakeInput,
    WeakAreaDiagnosisItem,
)
from app.services.document_loader import extract_document_segments

logger = logging.getLogger(__name__)

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
MULTISPACE_RE = re.compile(r"\s+")
OPTION_PREFIX_RE = re.compile(r"^(?:[أبجدهـa-dA-D1-4]\s*[\-\)\.\:]\s*)+")
TOKEN_RE = re.compile(r"[\u0600-\u06FF]{2,}|[A-Za-z0-9]{2,}")
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")

PLACEHOLDER_LABELS = {
    "exact topic of what was spoken",
    "first spoken point",
    "second spoken point",
    "main lesson topic",
    "main branch 1",
    "main concept branch",
    "sub-concept",
    "العنوان الرئيسي للحصة",
    "العنوان الفعلي لما يتحدث عنه التسجيل",
    "المحور الأول من الكلام",
    "المحور الثاني من الكلام",
    "نقطة فرعية مذكورة في النص",
    "مفهوم فرعي دقيق",
}

MAX_TREE_DEPTH = 6
MAX_TREE_NODES = 120
MAX_CHILDREN_PER_NODE = 12

GROUP_LABEL_HINT_RE = re.compile(
    r"(?:أنواع|انواع|أقسام|اقسام|مكونات|مكوّنات|عناصر|مراحل|خطوات|أمثلة|امثلة|"
    r"أسباب|اسباب|خصائص|مميزات|عيوب|وظائف|شروط|طرق|قوانين|أنظمة|انظمة|فروع|"
    r"تصنيفات|أجزاء|اجزاء|أشكال|اشكال|فوائد|نتائج|عوامل|مبادئ|استخدامات|تطبيقات|"
    r"\b(?:types|kinds|categories|components|stages|steps|examples|causes|properties|"
    r"features|methods|parts|laws|factors|benefits|uses|applications|branches)\b)",
    re.IGNORECASE,
)
LIST_INTRO_RE = re.compile(
    r"^(.*?)(?:\b(?:وهي|وهم|هي|تشمل|يشمل|تتضمن|يتضمن|تتكون من|يتكون من|تنقسم إلى|ينقسم إلى|"
    r"تنقسم الى|ينقسم الى|مثل|منها|أهمها|اهمها|كالتالي|التالية|الآتية|على النحو التالي|"
    r"includes?|such as|consists? of|divided into|are|namely)\s*[:：]?|[:：])\s*(.+)$",
    re.IGNORECASE,
)
NUMBERED_ITEM_RE = re.compile(r"(?:^|\s)(?:\d+[\-\)\.]|[أبجدهوز]\s*[\-\)\.]|[\u2022•\-])\s+")
LEADING_ORDINAL_RE = re.compile(
    r"^(?:أولاً|اولا|ثانياً|ثانيا|ثالثاً|ثالثا|رابعاً|رابعا|خامساً|خامسا|سادساً|سادسا|"
    r"\d+\s*[\-\)\.\:]|[\u2022•\-]\s*|و(?=(?:ال|[A-Za-z])))\s*",
    re.IGNORECASE,
)
ITEM_COLON_DEF_RE = re.compile(r"^([^:：\-—]{2,70}?)\s*(?:[:：]|—|\s-\s)\s*(.{6,})$")
ITEM_PAREN_DEF_RE = re.compile(r"^([^()]{2,65}?)\s*\(([^()]{6,180})\)\s*$")
GENERIC_FILENAME_TITLE_RE = re.compile(
    r"^(?:(?:photo|img|image|screenshot|whatsapp[\s_-]*image|pxl|dsc|dcim|scan|cam|vid|video|"
    r"audio|voice|recording|media|file|doc|page|slide|attachment|upload)[\s_-]*[\d_\-\s.]*|"
    r"[\d_\-\s.]+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$",
    re.IGNORECASE,
)
STATUS_BAR_NOISE_RE = re.compile(
    r"(?:\b\d{1,2}\s*:\s*\d{2}\b|\b\d{1,3}\s*%|\b\d{1,2}\s*/\s*\d{1,2}\b)",
)


def is_generic_filename_title(title: str | None) -> bool:
    """Detect raw camera/screenshot/upload filenames (e.g. photo_2026-11-28_13-53-25) that must never be a root topic."""
    raw = (title or "").strip()
    if not raw or len(raw) < 2:
        return True
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", raw).strip()
    if not stem or len(stem) < 2:
        return True
    return bool(GENERIC_FILENAME_TITLE_RE.match(stem))


def derive_topic_title_from_segments(segments: list[AnalysisSegmentInput], lang: str) -> str:
    """Derive a clean academic root heading from actual content lines, stripping phone status-bar artifacts."""
    for seg in segments:
        for line in re.split(r"[\n،,.!?؟]+", seg.text or ""):
            cleaned = STATUS_BAR_NOISE_RE.sub(" ", line)
            cleaned = MULTISPACE_RE.sub(" ", cleaned).strip(" -–—:：•*#")
            if len(cleaned) >= 4 and (ARABIC_CHAR_RE.search(cleaned) or LATIN_CHAR_RE.search(cleaned)):
                words = cleaned.split()
                candidate = " ".join(words[:7])
                if len(candidate) >= 4 and not is_generic_filename_title(candidate):
                    return clean_str(candidate, max_len=72)
    return "ملخص محتوى المحاضرة" if lang == "ar" else "Lecture Overview"


def _normalize_token(tok: str) -> str:
    t = ARABIC_DIACRITICS_RE.sub("", tok.lower().strip())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ة", "ه").replace("ى", "ي")
    # Strip common Arabic definite article "ال" for stem matching
    if len(t) > 4 and t.startswith("ال"):
        t = t[2:]
    return t


def extract_content_tokens(text: str) -> set[str]:
    return {_normalize_token(m) for m in TOKEN_RE.findall(text or "") if len(m) >= 2}


def compute_grounding_score(generated_text: str, transcript_tokens: set[str]) -> float:
    """Measure fraction of generated tokens grounded in the actual spoken transcript."""
    gen_tokens = extract_content_tokens(generated_text)
    if not gen_tokens or not transcript_tokens:
        return 1.0
    hits = 0
    for gt in gen_tokens:
        if gt in transcript_tokens:
            hits += 1
        elif len(gt) >= 4 and any(gt in tt or tt in gt for tt in transcript_tokens if len(tt) >= 4):
            hits += 1
    return hits / len(gen_tokens)


def collect_tree_text(node: ConceptGraphNode) -> str:
    parts = [node.labelAr or "", node.labelEn or "", node.summaryAr or ""]
    for ch in node.children:
        parts.append(collect_tree_text(ch))
    return " ".join(parts)


def build_grounded_fallback_tree(
    segments: list[AnalysisSegmentInput],
    lesson_title: str,
    lang: str,
) -> ConceptGraphNode:
    """Construct a 100%-faithful concept tree directly from actual spoken clauses."""
    clauses: list[tuple[int, str]] = []
    for seg in segments:
        raw_parts = [p.strip() for p in re.split(r"[،,.!?؟\n]+", seg.text) if len(p.strip()) >= 4]
        if len(raw_parts) <= 1 and len(seg.text.split()) >= 8:
            # Split unpunctuated ASR speech cleanly on natural Arabic/English discourse boundaries
            raw_parts = [
                p.strip()
                for p in re.split(r"\s+(?:و(?:لكن|بعدين|أطلع|اطلع|اركب)?|ولا|بس|ثم|and|then|but)\s+", seg.text)
                if len(p.strip()) >= 4
            ]
        if raw_parts:
            for part in raw_parts:
                clauses.append((seg.start_seconds, part))
        elif seg.text.strip():
            clauses.append((seg.start_seconds, seg.text.strip()))

    root_label = (
        clean_str(lesson_title, max_len=80)
        if lesson_title and not is_generic_filename_title(lesson_title)
        else derive_topic_title_from_segments(segments, lang)
    )
    children: list[ConceptGraphNode] = []
    for idx, (secs, text) in enumerate(clauses[:18], start=1):
        lbl = clean_str(text, max_len=75)
        children.append(
            ConceptGraphNode(
                id=f"node-{idx + 1}",
                label=lbl,
                labelAr=lbl,
                labelEn=lbl,
                summaryAr=clean_str(text, max_len=240),
                startSeconds=secs,
                timestamp=format_seconds(secs),
                children=[],
            )
        )

    return ConceptGraphNode(
        id="root-1",
        label=root_label,
        labelAr=root_label,
        labelEn=root_label,
        summaryAr=clean_str(" ".join(s.text for s in segments[:2]), max_len=220) if segments else None,
        startSeconds=0,
        timestamp="00:00",
        children=children,
    )


def format_seconds(seconds: int) -> str:
    safe = max(0, int(seconds))
    hours, rem = divmod(safe, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp_seconds(value: object, fallback: int = 0) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, int(round(value)))
    raw = str(value or "").strip()
    if not raw:
        return max(0, fallback)
    if raw.isdigit():
        return max(0, int(raw))
    parts = raw.split(":")
    try:
        nums = [int(float(p.strip())) for p in parts]
    except ValueError:
        return max(0, fallback)
    if any(n < 0 for n in nums):
        return max(0, fallback)
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return max(0, fallback)


def detect_primary_language(text: str, hint: str | None = None) -> str:
    clean_hint = (hint or "").strip().lower()
    if clean_hint and clean_hint not in ("auto", "detect", "any", "mix", "mixed", "bilingual", "source", "original"):
        return clean_hint[:8]
    ar_count = len(ARABIC_CHAR_RE.findall(text))
    lat_count = len(LATIN_CHAR_RE.findall(text))
    if ar_count >= 12 or (ar_count > 0 and ar_count >= lat_count * 0.25):
        return "ar"
    return "en"


def resolve_explanation_mode(
    req_language: str | None = None,
    req_explanation_language: str | None = None,
) -> ExplanationLanguageMode:
    """Resolve strict explanation output mode: 'ar' (Pure Arabic), 'mix' (Authentic Source Mix), or 'en' (Pure English)."""
    raw = (req_explanation_language or req_language or "").strip().lower()
    if raw in ("ar", "arabic", "ar_only", "pure_ar"):
        return "ar"
    if raw in ("en", "english", "en_only", "pure_en"):
        return "en"
    # Default and explicit mixed/bilingual/auto/other-language sources preserve the authentic source language mix
    return "mix"


def clean_str(val: object, max_len: int = 240, default: str = "") -> str:
    text = MULTISPACE_RE.sub(" ", str(val or "")).strip()
    if not text:
        return default
    return text[:max_len]


def extract_json_payload(raw_text: str) -> dict | list | None:
    """Robustly parse JSON from an LLM response even when wrapped in prose or markdown fences."""
    if not raw_text:
        return None

    candidates: list[str] = []
    fence_match = CODE_FENCE_RE.search(raw_text)
    if fence_match:
        candidates.append(fence_match.group(1).strip())
    candidates.append(raw_text.strip())

    # Locate outermost JSON object or array
    first_obj = raw_text.find("{")
    last_obj = raw_text.rfind("}")
    if first_obj != -1 and last_obj > first_obj:
        candidates.append(raw_text[first_obj : last_obj + 1])

    first_arr = raw_text.find("[")
    last_arr = raw_text.rfind("]")
    if first_arr != -1 and last_arr > first_arr:
        candidates.append(raw_text[first_arr : last_arr + 1])

    for cand in candidates:
        cleaned = TRAILING_COMMA_RE.sub(r"\1", cand).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            # Strip stray control characters inside strings and retry once
            sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
            try:
                parsed = json.loads(sanitized)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except json.JSONDecodeError:
                continue

    return None


def prepare_segments(
    segments: list[AnalysisSegmentInput],
    raw_text: str | None = None,
) -> list[AnalysisSegmentInput]:
    """Normalize input segments or split raw text into timestamped study paragraphs."""
    normalized: list[AnalysisSegmentInput] = []
    for seg in segments:
        txt = clean_str(seg.text, max_len=3500)
        if not txt:
            continue
        start_s = max(0, int(seg.start_seconds or 0))
        end_s = max(start_s, int(seg.end_seconds or start_s))
        ts = seg.timestamp or format_seconds(start_s)
        normalized.append(
            AnalysisSegmentInput(
                start_seconds=start_s,
                end_seconds=end_s,
                timestamp=ts,
                speaker=seg.speaker,
                text=txt,
            )
        )

    if normalized:
        normalized.sort(key=lambda s: s.start_seconds)
        return normalized

    cleaned_raw = (raw_text or "").strip()
    if not cleaned_raw:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned_raw) if p.strip()]
    if len(paragraphs) == 1 and len(paragraphs[0]) > 500:
        sentences = re.split(r"(?<=[.!؟?])\s+", paragraphs[0])
        paragraphs = []
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) > 420 and buf:
                paragraphs.append(buf.strip())
                buf = sent
            else:
                buf = f"{buf} {sent}".strip()
        if buf:
            paragraphs.append(buf.strip())

    for idx, para in enumerate(paragraphs[:200]):
        start_s = idx * 30
        normalized.append(
            AnalysisSegmentInput(
                start_seconds=start_s,
                end_seconds=start_s + 28,
                timestamp=format_seconds(start_s),
                text=para[:3500],
            )
        )
    return normalized


def build_condensed_transcript(
    segments: list[AnalysisSegmentInput],
    max_chars: int = 12000,
) -> str:
    """Format timestamped transcript covering the full timeline within the LLM context budget."""
    lines = [
        f"[{seg.timestamp or format_seconds(seg.start_seconds)}] {seg.text}"
        for seg in segments
    ]
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    # Evenly sample across the full timeline so start, middle, and end are all represented
    total = len(lines)
    budget_per_line = max(120, max_chars // max(1, min(total, 65)))
    stride = max(1, total // 65)
    sampled: list[str] = []
    used = 0
    for idx in range(0, total, stride):
        line = lines[idx][:budget_per_line]
        if used + len(line) + 1 > max_chars:
            break
        sampled.append(line)
        used += len(line) + 1
    if (total - 1) % stride != 0 and used + len(lines[-1][:budget_per_line]) <= max_chars:
        sampled.append(lines[-1][:budget_per_line])
    return "\n".join(sampled)


def snap_to_segment_timestamp(
    candidate_secs: int,
    segments: list[AnalysisSegmentInput],
    max_duration: int,
) -> int:
    """Anchor an LLM-produced timestamp to the closest valid transcript segment timestamp."""
    if not segments:
        return max(0, min(candidate_secs, max_duration)) if max_duration > 0 else max(0, candidate_secs)
    clamped = max(0, candidate_secs)
    if max_duration > 0:
        clamped = min(clamped, max_duration)
    best = min(segments, key=lambda s: abs(s.start_seconds - clamped))
    return best.start_seconds


def count_tree_nodes(node: ConceptGraphNode | None) -> int:
    if node is None:
        return 0
    return 1 + sum(count_tree_nodes(child) for child in node.children)


def normalize_chapters(
    raw_items: object,
    segments: list[AnalysisSegmentInput],
    duration_seconds: int,
    lesson_title: str,
    lang: str,
) -> list[ChapterItem]:
    """Validate, timestamp-ground, sort, and deduplicate chapters; fallback deterministically if empty."""
    parsed_list = raw_items if isinstance(raw_items, list) else []
    max_dur = max(
        duration_seconds,
        max((s.end_seconds for s in segments), default=0),
    )

    chapters: list[ChapterItem] = []
    seen_starts: set[int] = set()

    for idx, item in enumerate(parsed_list):
        if not isinstance(item, dict):
            continue
        title_ar = clean_str(
            item.get("title_ar") or item.get("titleAr") or item.get("title"),
            max_len=160,
        )
        title_en = clean_str(
            item.get("title_en") or item.get("titleEn") or item.get("title") or title_ar,
            max_len=160,
        )
        if not title_ar and not title_en:
            continue
        if not title_ar:
            title_ar = title_en
        if not title_en:
            title_en = title_ar

        raw_ts = item.get("start_seconds")
        if raw_ts is None:
            raw_ts = item.get("startSeconds")
        if raw_ts is None:
            raw_ts = item.get("timestamp")

        secs = parse_timestamp_seconds(raw_ts, fallback=0)
        secs = snap_to_segment_timestamp(secs, segments, max_dur)

        # Avoid duplicate chapters at identical timestamps
        if secs in seen_starts and len(segments) > len(seen_starts):
            continue
        seen_starts.add(secs)

        chapters.append(
            ChapterItem(
                id=f"ch-{idx + 1}",
                title_ar=title_ar,
                title_en=title_en,
                start_seconds=secs,
                timestamp=format_seconds(secs),
            )
        )

    chapters.sort(key=lambda c: c.start_seconds)
    chapters = chapters[:12]

    # Deterministic fallback so chapters are ALWAYS meaningful even for short clips
    if not chapters and segments:
        target_count = min(5, max(1, len(segments)))
        step = max(1, len(segments) // target_count)
        for idx, seg_idx in enumerate(range(0, len(segments), step)):
            if len(chapters) >= target_count:
                break
            seg = segments[seg_idx]
            snippet = clean_str(seg.text, max_len=64)
            fallback_ar = (
                f"{lesson_title or 'الجزء'} — {snippet}"
                if idx == 0 and lesson_title
                else (snippet or f"المحور {idx + 1}")
            )[:120]
            fallback_en = (
                fallback_ar
                if lang == "en"
                else f"Section {idx + 1}: {snippet[:48]}"
            )[:120]
            chapters.append(
                ChapterItem(
                    id=f"ch-{idx + 1}",
                    title_ar=fallback_ar,
                    title_en=fallback_en,
                    start_seconds=seg.start_seconds,
                    timestamp=format_seconds(seg.start_seconds),
                )
            )

    for idx, ch in enumerate(chapters, start=1):
        ch.id = f"ch-{idx}"

    return chapters


def _split_enumerated_items(list_segment: str) -> list[str]:
    """Split a numbered, bulleted, or comma-separated enumeration into clean distinct items."""
    text = (list_segment or "").strip().rstrip(".،؛;")
    if not text:
        return []

    # 1. Explicit numbered/bulleted items (e.g. "1- أ 2- ب 3- ج")
    if len(NUMBERED_ITEM_RE.findall(text)) >= 2:
        raw_parts = NUMBERED_ITEM_RE.split(text)
    # 2. Comma / Arabic comma / semicolon separated items (keep parentheticals intact)
    elif any(sep in text for sep in ("،", ",", "؛", ";")):
        raw_parts = []
        buf: list[str] = []
        paren_depth = 0
        for ch in text:
            if ch in "([":
                paren_depth += 1
            elif ch in ")]" and paren_depth > 0:
                paren_depth -= 1
            if paren_depth == 0 and ch in ("،", ",", "؛", ";"):
                raw_parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        if buf:
            raw_parts.append("".join(buf))
    else:
        return []

    # Handle trailing Arabic "و..." or English "and ..." inside last comma-split segment
    expanded_parts: list[str] = []
    for idx, part in enumerate(raw_parts):
        p = part.strip().strip(".،؛; ")
        if not p:
            continue
        if idx == len(raw_parts) - 1 and len(raw_parts) >= 2:
            # Strip leading Arabic conjunction "و " / "و" before final item (e.g. "والذكاء الفائق")
            if p.startswith("و "):
                p = p[2:].strip()
            elif p.startswith("وال") and len(p) > 4:
                p = p[1:].strip()
            elif p.lower().startswith("and "):
                p = p[4:].strip()
        p = LEADING_ORDINAL_RE.sub("", p).strip().strip(".،؛; ")
        if 2 <= len(p) <= 140:
            expanded_parts.append(p)

    # Deduplicate while preserving order
    unique: list[str] = []
    seen: set[str] = set()
    for item in expanded_parts:
        key = _normalize_token(item)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)

    return unique


def _split_item_name_and_meaning(item: str, parent_label: str, lang: str) -> tuple[str, str]:
    """Separate an enumerated item's title from its inline meaning/definition if present."""
    m_colon = ITEM_COLON_DEF_RE.match(item)
    if m_colon:
        name = clean_str(m_colon.group(1), max_len=85)
        meaning = clean_str(m_colon.group(2), max_len=240)
        if name and meaning:
            return name, meaning

    m_paren = ITEM_PAREN_DEF_RE.match(item)
    if m_paren:
        name = clean_str(m_paren.group(1), max_len=85)
        meaning = clean_str(m_paren.group(2), max_len=240)
        if name and meaning:
            return name, meaning

    name = clean_str(item, max_len=85)
    fallback_meaning = (
        f"أحد عناصر «{parent_label}» المذكورة في الشرح."
        if lang == "ar"
        else f"Part of \"{parent_label}\" covered in the lecture."
    )
    return name, fallback_meaning


def expand_enumerated_summaries(
    root: ConceptGraphNode,
    lang: str,
) -> ConceptGraphNode:
    """Turn lists/types/steps trapped inside leaf descriptions into real child branch nodes."""
    node_counter = [count_tree_nodes(root)]

    def _visit(node: ConceptGraphNode, depth: int) -> None:
        # Recurse into existing children first
        for child in list(node.children):
            _visit(child, depth + 1)

        if depth >= MAX_TREE_DEPTH or node_counter[0] >= MAX_TREE_NODES:
            return

        summary = (node.summaryAr or "").strip()
        if not summary or len(summary) < 10:
            return

        # Only auto-expand when this node has NO children yet (or very few compared to an explicit list)
        if len(node.children) > 0:
            return

        parent_label = node.labelAr or node.label or ""
        is_group_label = bool(GROUP_LABEL_HINT_RE.search(parent_label))

        intro_text = ""
        list_candidate = ""
        m_intro = None
        numbered_matches = list(NUMBERED_ITEM_RE.finditer(summary))
        if len(numbered_matches) >= 2:
            first_num_pos = numbered_matches[0].start()
            if first_num_pos > 0:
                intro_text = clean_str(summary[:first_num_pos], max_len=180).rstrip(":： ")
            list_candidate = summary[first_num_pos:].strip()
        else:
            m_intro = LIST_INTRO_RE.match(summary)
            if m_intro:
                intro_text = clean_str(m_intro.group(1), max_len=180).rstrip(":： ")
                list_candidate = m_intro.group(2).strip()
            elif is_group_label:
                list_candidate = summary

        if not list_candidate:
            return

        items = _split_enumerated_items(list_candidate)
        # Require at least 2 distinct concise items (and avoid splitting long prose sentences accidentally)
        if len(items) < 2 or len(items) > MAX_CHILDREN_PER_NODE:
            return
        if not is_group_label and not m_intro and len(numbered_matches) < 2 and any(len(it.split()) > 12 for it in items):
            return

        parent_norm = _normalize_token(parent_label)
        added_children: list[ConceptGraphNode] = []
        for raw_item in items:
            if node_counter[0] >= MAX_TREE_NODES:
                break
            name, meaning = _split_item_name_and_meaning(raw_item, parent_label, lang)
            if not name or _normalize_token(name) == parent_norm:
                continue
            node_counter[0] += 1
            added_children.append(
                ConceptGraphNode(
                    id=f"node-exp-{node_counter[0]}",
                    label=name,
                    labelAr=name,
                    labelEn=name,
                    summaryAr=meaning,
                    startSeconds=node.startSeconds,
                    timestamp=node.timestamp,
                    children=[],
                )
            )

        if len(added_children) >= 2:
            node.children = added_children
            # Keep parent's description focused strictly on the parent's meaning, NOT repeating the list
            if intro_text and len(intro_text) >= 12:
                node.summaryAr = intro_text
            else:
                node.summaryAr = (
                    f"ينقسم مفهوم «{parent_label}» إلى {len(added_children)} فروع رئيسية موضحة في الخريطة."
                    if lang == "ar"
                    else f"\"{parent_label}\" branches into {len(added_children)} specific items shown on the map."
                )

    _visit(root, 1)
    return root


def collapse_redundant_wrappers(root: ConceptGraphNode) -> ConceptGraphNode:
    """Eliminate duplicate single-child wrapper nodes where parent and child share the same label."""
    def _clean(node: ConceptGraphNode) -> None:
        for child in node.children:
            _clean(child)

        # Collapse A -> A -> [B, C] into A -> [B, C]
        while len(node.children) == 1:
            only_child = node.children[0]
            if not only_child.children:
                break
            if _normalize_token(node.labelAr or node.label) == _normalize_token(only_child.labelAr or only_child.label):
                if (not node.summaryAr or len(node.summaryAr) < 12) and only_child.summaryAr:
                    node.summaryAr = only_child.summaryAr
                node.children = only_child.children
            else:
                break

    _clean(root)
    return root


def normalize_concept_graph(
    raw_tree: object,
    segments: list[AnalysisSegmentInput],
    duration_seconds: int,
    lesson_title: str,
    lang: str,
    explanation_mode: ExplanationLanguageMode | None = None,
    source_lang: str | None = None,
) -> ConceptGraphNode:
    """Sanitize and bound hierarchical NotebookLM tree; build grounded fallback if needed."""
    max_dur = max(
        duration_seconds,
        max((s.end_seconds for s in segments), default=0),
    )
    counter = [0]

    def _walk(node_obj: dict, depth: int) -> ConceptGraphNode | None:
        if depth > MAX_TREE_DEPTH or counter[0] >= MAX_TREE_NODES:
            return None
        counter[0] += 1
        node_idx = counter[0]

        label_ar = clean_str(
            node_obj.get("labelAr")
            or node_obj.get("label_ar")
            or node_obj.get("label")
            or node_obj.get("title"),
            max_len=120,
        )
        label_en = clean_str(
            node_obj.get("labelEn")
            or node_obj.get("label_en")
            or node_obj.get("label")
            or label_ar,
            max_len=120,
        )
        # Reject unreplaced template placeholder strings (e.g. "First spoken point")
        if label_ar.lower().strip() in PLACEHOLDER_LABELS or (label_ar.startswith("<") and label_ar.endswith(">")):
            label_ar = ""
        if label_en.lower().strip() in PLACEHOLDER_LABELS or (label_en.startswith("<") and label_en.endswith(">")):
            label_en = ""

        summary_ar = clean_str(
            node_obj.get("summaryAr")
            or node_obj.get("summary_ar")
            or node_obj.get("summaryEn")
            or node_obj.get("summary_en")
            or node_obj.get("summary")
            or node_obj.get("description"),
            max_len=240,
        ) or None

        if not label_ar and not label_en:
            if summary_ar:
                label_ar = clean_str(summary_ar, max_len=64)
                label_en = label_ar
            else:
                return None
        if not label_ar:
            label_ar = label_en
        if not label_en:
            label_en = label_ar

        if explanation_mode == "en":
            label_ar = label_en
        elif explanation_mode == "ar":
            label_en = label_ar

        raw_ts = node_obj.get("startSeconds")
        if raw_ts is None:
            raw_ts = node_obj.get("start_seconds")
        if raw_ts is None:
            raw_ts = node_obj.get("timestamp")
        secs = 0 if depth == 1 else snap_to_segment_timestamp(
            parse_timestamp_seconds(raw_ts, fallback=0),
            segments,
            max_dur,
        )

        children: list[ConceptGraphNode] = []
        raw_children = node_obj.get("children")
        if isinstance(raw_children, list) and depth < MAX_TREE_DEPTH:
            for ch in raw_children[:MAX_CHILDREN_PER_NODE]:
                if isinstance(ch, dict):
                    built = _walk(ch, depth + 1)
                    if built is not None:
                        children.append(built)

        display_label = label_en if (explanation_mode == "en" or (explanation_mode is None and lang != "ar")) else label_ar
        return ConceptGraphNode(
            id="root-1" if depth == 1 else f"node-{node_idx}",
            label=display_label,
            labelAr=label_ar,
            labelEn=label_en,
            summaryAr=summary_ar,
            startSeconds=secs,
            timestamp=format_seconds(secs),
            children=children,
        )

    if isinstance(raw_tree, dict):
        built_root = _walk(raw_tree, 1)
        if built_root is not None:
            # Never allow raw camera/screenshot filenames (e.g. photo_2026-11-28_13-53-25) as root node label
            if is_generic_filename_title(built_root.labelAr) and is_generic_filename_title(built_root.labelEn):
                derived = (
                    clean_str(lesson_title, max_len=80)
                    if lesson_title and not is_generic_filename_title(lesson_title)
                    else derive_topic_title_from_segments(segments, lang)
                )
                built_root.label = derived
                built_root.labelAr = derived
                built_root.labelEn = derived

            # Anti-hallucination guard: verify generated concepts actually match the transcript.
            # When translating across scripts (e.g., Arabic source -> Pure English or English source -> Pure Arabic),
            # exact lexical token overlap is naturally near 0, so validate structural completeness instead.
            effective_source = source_lang or detect_primary_language(" ".join(s.text for s in segments), None)
            is_cross_script_translation = (
                (explanation_mode == "en" and effective_source == "ar")
                or (explanation_mode == "ar" and effective_source == "en")
            )
            transcript_tokens = extract_content_tokens(" ".join(s.text for s in segments))
            tree_text = collect_tree_text(built_root)
            grounding = compute_grounding_score(tree_text, transcript_tokens)
            if (
                grounding >= 0.14
                or len(transcript_tokens) < 4
                or (is_cross_script_translation and (len(built_root.children) >= 1 or len(tree_text) >= 20))
            ):
                return collapse_redundant_wrappers(expand_enumerated_summaries(built_root, lang))
            logger.warning(
                "Detected off-topic concept graph (grounding=%.2f); falling back to transcript-grounded tree.",
                grounding,
            )

    # Deterministic 100%-faithful fallback grounded directly in spoken transcript clauses
    return collapse_redundant_wrappers(
        expand_enumerated_summaries(build_grounded_fallback_tree(segments, lesson_title, lang), lang)
    )


def normalize_quiz_questions(
    raw_items: object,
    segments: list[AnalysisSegmentInput],
    quiz_count: int,
    lang: str,
    explanation_mode: ExplanationLanguageMode | None = None,
) -> list[QuizQuestionItem]:
    """Validate MCQs (exactly 4 options, valid answer index 0..3, scientific explanation)."""
    parsed_list = raw_items if isinstance(raw_items, list) else []
    questions: list[QuizQuestionItem] = []

    for idx, item in enumerate(parsed_list):
        if not isinstance(item, dict):
            continue
        q_ar = clean_str(
            item.get("questionAr") or item.get("question_ar") or item.get("question"),
            max_len=360,
        )
        q_en = clean_str(
            item.get("questionEn") or item.get("question_en") or item.get("question") or q_ar,
            max_len=360,
        )
        if not q_ar and not q_en:
            continue
        if not q_ar:
            q_ar = q_en
        if not q_en:
            q_en = q_ar

        opts_ar_cand = item.get("optionsAr") or item.get("options_ar") or item.get("options")
        opts_en_cand = item.get("optionsEn") or item.get("options_en") or item.get("options")
        opts_ar_raw = opts_ar_cand if isinstance(opts_ar_cand, list) and len(opts_ar_cand) >= 4 else opts_en_cand
        opts_en_raw = opts_en_cand if isinstance(opts_en_cand, list) and len(opts_en_cand) >= 4 else opts_ar_raw
        if not isinstance(opts_ar_raw, list) or len(opts_ar_raw) < 4:
            continue

        default_opt_prefix = "Option" if (explanation_mode == "en" or lang == "en") else "الاختيار"
        opts_ar = [
            OPTION_PREFIX_RE.sub("", clean_str(o, max_len=180, default=f"{default_opt_prefix} {i + 1}")).strip()
            or f"{default_opt_prefix} {i + 1}"
            for i, o in enumerate(opts_ar_raw[:4])
        ]
        if isinstance(opts_en_raw, list) and len(opts_en_raw) >= 4:
            opts_en = [
                OPTION_PREFIX_RE.sub("", clean_str(o, max_len=180, default=opts_ar[i])).strip()
                or opts_ar[i]
                for i, o in enumerate(opts_en_raw[:4])
            ]
        else:
            opts_en = list(opts_ar)

        raw_correct = item.get("correctIndex")
        if raw_correct is None:
            raw_correct = item.get("correct_index", 0)
        try:
            correct_idx = int(raw_correct)
        except (TypeError, ValueError):
            correct_idx = 0
        correct_idx = max(0, min(3, correct_idx))

        exp_ar = clean_str(
            item.get("explanationAr") or item.get("explanation_ar") or item.get("explanation") or item.get("explanationEn") or item.get("explanation_en"),
            max_len=400,
            default=f"الإجابة الصحيحة هي: {opts_ar[correct_idx]}." if lang == "ar" and explanation_mode != "en" else f"Correct answer: {opts_en[correct_idx]}.",
        )
        exp_en = clean_str(
            item.get("explanationEn") or item.get("explanation_en") or item.get("explanation") or exp_ar,
            max_len=400,
            default=f"Correct answer: {opts_en[correct_idx]}.",
        )

        if explanation_mode == "en":
            q_ar = q_en
            opts_ar = list(opts_en)
            exp_ar = exp_en
        elif explanation_mode == "ar":
            q_en = q_ar
            opts_en = list(opts_ar)
            exp_en = exp_ar

        raw_ts = item.get("startSeconds") if item.get("startSeconds") is not None else item.get("timestamp")
        start_secs = parse_timestamp_seconds(raw_ts, fallback=0) if raw_ts is not None else None
        if start_secs is not None and segments:
            start_secs = snap_to_segment_timestamp(start_secs, segments, max((s.end_seconds for s in segments), default=0))

        questions.append(
            QuizQuestionItem(
                id=f"ai-q-{len(questions) + 1}",
                questionAr=q_ar,
                questionEn=q_en,
                optionsAr=opts_ar,
                optionsEn=opts_en,
                correctIndex=correct_idx,
                explanationAr=exp_ar,
                explanationEn=exp_en,
                startSeconds=start_secs,
                timestamp=format_seconds(start_secs) if start_secs is not None else None,
            )
        )

        if len(questions) >= quiz_count:
            break

    return questions


def build_mistakes_context(mistakes: list[StudentMistakeInput], max_chars: int = 8000) -> str:
    """Format a student's real exam mistakes concisely for strictly grounded AI diagnosis."""
    lines: list[str] = []
    used = 0
    for idx, m in enumerate(mistakes[:20], start=1):
        parts = [f"#{idx} [{m.subject or m.exam_title or 'عام'}] السؤال: {clean_str(m.question, 260)}"]
        if m.student_answer:
            parts.append(f"إجابة الطالب الخاطئة: {clean_str(m.student_answer, 140)}")
        if m.correct_answer:
            parts.append(f"الإجابة الصحيحة: {clean_str(m.correct_answer, 140)}")
        if m.explanation:
            parts.append(f"التفسير المرجعي: {clean_str(m.explanation, 200)}")
        block = " | ".join(parts)
        if used + len(block) + 1 > max_chars:
            break
        lines.append(block)
        used += len(block) + 1
    return "\n".join(lines)


def normalize_coach_report(
    raw_payload: object,
    mistakes: list[StudentMistakeInput],
    lang: str,
) -> StudentCoachReport:
    """Validate AI weak-area diagnosis output with deterministic grounded fallback."""
    data = raw_payload if isinstance(raw_payload, dict) else {}

    overview_ar = clean_str(
        data.get("overviewAr") or data.get("overview_ar") or data.get("overview"),
        max_len=450,
    )
    overview_en = clean_str(
        data.get("overviewEn") or data.get("overview_en") or data.get("overview") or overview_ar,
        max_len=450,
    )

    raw_plan_ar = data.get("revisionPlanAr") or data.get("revision_plan_ar") or data.get("revision_plan") or []
    raw_plan_en = data.get("revisionPlanEn") or data.get("revision_plan_en") or raw_plan_ar
    plan_ar = [clean_str(p, max_len=220) for p in raw_plan_ar[:5] if clean_str(p)] if isinstance(raw_plan_ar, list) else []
    plan_en = [clean_str(p, max_len=220) for p in raw_plan_en[:5] if clean_str(p)] if isinstance(raw_plan_en, list) else []

    raw_diags = data.get("diagnoses") or data.get("weak_areas") or []
    diagnoses: list[WeakAreaDiagnosisItem] = []
    if isinstance(raw_diags, list):
        for idx, item in enumerate(raw_diags[:8]):
            if not isinstance(item, dict):
                continue
            topic_ar = clean_str(item.get("topicAr") or item.get("topic_ar") or item.get("topic"), max_len=140)
            topic_en = clean_str(item.get("topicEn") or item.get("topic_en") or item.get("topic") or topic_ar, max_len=140)
            if not topic_ar and not topic_en:
                continue
            if not topic_ar:
                topic_ar = topic_en
            if not topic_en:
                topic_en = topic_ar

            sev_raw = str(item.get("severity") or "high").lower().strip()
            severity = sev_raw if sev_raw in ("high", "medium", "low") else "high"
            subject_ar = clean_str(
                item.get("subjectAr") or item.get("subject_ar") or item.get("subject"),
                max_len=100,
                default=(mistakes[min(idx, len(mistakes) - 1)].subject or mistakes[min(idx, len(mistakes) - 1)].exam_title or "مراجعة عامة") if mistakes else "مراجعة عامة",
            )
            cause_ar = clean_str(
                item.get("rootCauseAr") or item.get("root_cause_ar") or item.get("rootCause"),
                max_len=320,
                default="خلط مفاهيمي يحتاج إلى مراجعة دقيقة للفرق بين الإجابة المختارة والإجابة الصحيحة.",
            )
            cause_en = clean_str(
                item.get("rootCauseEn") or item.get("root_cause_en") or item.get("rootCause") or cause_ar,
                max_len=320,
            )
            tip_ar = clean_str(
                item.get("actionTipAr") or item.get("action_tip_ar") or item.get("actionTip"),
                max_len=320,
                default="أعد مراجعة القاعدة الأساسية وحل 3 أسئلة تطبيقية مشابهة لتثبيت الفكرة.",
            )
            tip_en = clean_str(
                item.get("actionTipEn") or item.get("action_tip_en") or item.get("actionTip") or tip_ar,
                max_len=320,
            )
            diagnoses.append(
                WeakAreaDiagnosisItem(
                    id=f"diag-{len(diagnoses) + 1}",
                    topicAr=topic_ar,
                    topicEn=topic_en,
                    subjectAr=subject_ar,
                    severity=severity,  # type: ignore[arg-type]
                    rootCauseAr=cause_ar,
                    rootCauseEn=cause_en,
                    actionTipAr=tip_ar,
                    actionTipEn=tip_en,
                )
            )

    # Deterministic fallback grounded directly in the actual student mistakes
    if not diagnoses and mistakes:
        for idx, m in enumerate(mistakes[:5]):
            topic = clean_str(m.question, max_len=95)
            subj = clean_str(m.subject or m.exam_title, max_len=100, default="اختبار سابق")
            cause = (
                f"اخترت «{m.student_answer}» بينما الإجابة الصحيحة هي «{m.correct_answer}»."
                if m.student_answer and m.correct_answer
                else (clean_str(m.explanation, 240) or "يحتاج هذا المفهوم إلى تثبيت إضافي قبل الاختبار القادم.")
            )
            tip = clean_str(m.explanation, 240) or "راجع الشرح المرتبط بهذا السؤال ثم أعد حله ضمن الكويز العلاجي."
            diagnoses.append(
                WeakAreaDiagnosisItem(
                    id=f"diag-{idx + 1}",
                    topicAr=topic,
                    topicEn=topic,
                    subjectAr=subj,
                    severity="high" if idx < 2 else "medium",
                    rootCauseAr=cause,
                    rootCauseEn=cause,
                    actionTipAr=tip,
                    actionTipEn=tip,
                )
            )

    if not overview_ar:
        overview_ar = (
            f"تم تحليل {len(mistakes)} خطأ من امتحاناتك السابقة وتحديد {len(diagnoses)} نقطة تركيز رئيسية لرفع مستواك سريعاً."
            if mistakes
            else "أداؤك مستقر حالياً ولا توجد أخطاء متكررة تستدعي تدخلاً فورياً."
        )
    if not overview_en:
        overview_en = (
            f"Analyzed {len(mistakes)} past exam mistakes and prioritized {len(diagnoses)} key focus areas."
            if mistakes
            else "Your performance is steady with no recurring mistakes detected."
        )

    if not plan_ar:
        plan_ar = [
            "راجع سبب الخطأ في كل سؤال وحدد الفرق الجوهري بين إجابتك والإجابة الصحيحة.",
            "ابدأ الكويز العلاجي الذكي للتدرب على أسئلة جديدة تقيس نفس المفاهيم.",
            "أعد حل الأسئلة الصعبة في بنك الأخطاء بعد 24 ساعة لضمان التثبيت.",
        ]
    if not plan_en:
        plan_en = list(plan_ar) if lang == "ar" else [
            "Review why each selected choice differed from the correct concept.",
            "Complete the AI remediation quiz targeting these exact topics.",
            "Re-test yourself from the Mistake Bank after 24 hours to lock in retention.",
        ]

    return StudentCoachReport(
        overviewAr=overview_ar,
        overviewEn=overview_en,
        revisionPlanAr=plan_ar,
        revisionPlanEn=plan_en,
        diagnoses=diagnoses,
    )


def _char_trigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", " ", ARABIC_DIACRITICS_RE.sub("", (text or "").lower())).strip()
    norm = norm.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def is_safe_polish_edit(original: str, polished: str) -> bool:
    """Verify an LLM ASR-proofread segment fixes typos without hallucinating or truncating content."""
    orig = clean_str(original, max_len=4000)
    cand = clean_str(polished, max_len=4000)
    if not orig or not cand:
        return False

    len_ratio = len(cand) / max(1, len(orig))
    if len_ratio < 0.45 or len_ratio > 2.0:
        return False

    orig_tri = _char_trigrams(orig)
    cand_tri = _char_trigrams(cand)
    if not orig_tri or not cand_tri:
        return True

    overlap = len(orig_tri & cand_tri) / max(1, min(len(orig_tri), len(cand_tri)))
    return overlap >= 0.28


def normalize_polished_batch(
    raw_payload: object,
    batch: list[AnalysisSegmentInput],
) -> list[AnalysisSegmentInput]:
    """Apply LLM-proofread text back onto each timestamped segment with strict anti-hallucination checks."""
    items: list[dict] = []
    if isinstance(raw_payload, dict):
        raw_list = raw_payload.get("segments") or raw_payload.get("corrected") or raw_payload.get("items") or []
        if isinstance(raw_list, list):
            items = [x for x in raw_list if isinstance(x, dict)]
    elif isinstance(raw_payload, list):
        items = [x for x in raw_payload if isinstance(x, dict)]

    by_index: dict[int, str] = {}
    for pos, item in enumerate(items, start=1):
        idx_raw = item.get("index") if item.get("index") is not None else item.get("id", pos)
        try:
            idx_num = int(str(idx_raw).strip().lstrip("#"))
        except ValueError:
            idx_num = pos
        text_val = clean_str(
            item.get("text") or item.get("polished") or item.get("corrected") or item.get("textAr"),
            max_len=4000,
        )
        if text_val:
            by_index[idx_num] = text_val

    out: list[AnalysisSegmentInput] = []
    for idx, seg in enumerate(batch, start=1):
        candidate = by_index.get(idx)
        chosen = candidate if (candidate and is_safe_polish_edit(seg.text, candidate)) else seg.text
        out.append(
            AnalysisSegmentInput(
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                timestamp=seg.timestamp or format_seconds(seg.start_seconds),
                speaker=seg.speaker,
                text=chosen,
            )
        )
    return out


def normalize_lecture_explanation(
    raw_payload: object,
    segments: list[AnalysisSegmentInput],
    lesson_title: str,
    duration_seconds: int,
    lang: str,
    language_mode: ExplanationLanguageMode = "mix",
) -> LectureExplanation:
    """Validate and normalize structured AI Tutor lecture explanation with grounded fallback."""
    data = raw_payload if isinstance(raw_payload, dict) else {}
    max_secs = max(duration_seconds, max((s.end_seconds for s in segments), default=0))
    is_en_mode = language_mode == "en"
    is_ar_mode = language_mode == "ar"

    raw_overview_ar = clean_str(
        data.get("overviewAr") or data.get("overview_ar") or data.get("overview") or data.get("introduction"),
        max_len=900,
    )
    raw_overview_en = clean_str(
        data.get("overviewEn") or data.get("overview_en") or data.get("overview") or data.get("introduction"),
        max_len=900,
    )
    if is_en_mode:
        overview_en = raw_overview_en or raw_overview_ar
        overview_ar = overview_en
    elif is_ar_mode:
        overview_ar = raw_overview_ar or raw_overview_en
        overview_en = overview_ar
    else:
        overview_ar = raw_overview_ar or raw_overview_en
        overview_en = raw_overview_en or overview_ar

    sections: list[ExplanationSectionItem] = []
    raw_sections = data.get("sections") or data.get("topics") or []
    if isinstance(raw_sections, list):
        for idx, item in enumerate(raw_sections[:10]):
            if not isinstance(item, dict):
                continue
            raw_title_ar = clean_str(item.get("titleAr") or item.get("title_ar") or item.get("title"), max_len=160)
            raw_title_en = clean_str(item.get("titleEn") or item.get("title_en") or item.get("title"), max_len=160)
            raw_exp_ar = clean_str(
                item.get("explanationAr") or item.get("explanation_ar") or item.get("explanation"),
                max_len=1600,
            )
            raw_exp_en = clean_str(
                item.get("explanationEn") or item.get("explanation_en") or item.get("explanation"),
                max_len=1600,
            )
            if not raw_title_ar and not raw_title_en and not raw_exp_ar and not raw_exp_en:
                continue

            if is_en_mode:
                title_en = raw_title_en or raw_title_ar or f"Section {idx + 1}"
                exp_en = raw_exp_en or raw_exp_ar or title_en
                title_ar = title_en
                exp_ar = exp_en
            elif is_ar_mode:
                title_ar = raw_title_ar or raw_title_en or f"المحور {idx + 1}"
                exp_ar = raw_exp_ar or raw_exp_en or title_ar
                title_en = title_ar
                exp_en = exp_ar
            else:
                title_ar = raw_title_ar or raw_title_en or (f"المحور {idx + 1}" if lang == "ar" else f"Section {idx + 1}")
                title_en = raw_title_en or title_ar
                exp_ar = raw_exp_ar or raw_exp_en or title_ar
                exp_en = raw_exp_en or exp_ar

            raw_ts = item.get("startSeconds") if item.get("startSeconds") is not None else item.get("timestamp")
            start_secs = parse_timestamp_seconds(raw_ts, fallback=segments[min(idx, len(segments) - 1)].start_seconds if segments else 0)
            if segments:
                start_secs = snap_to_segment_timestamp(start_secs, segments, max_secs)

            kp_ar_raw = item.get("keyPointsAr") or item.get("key_points_ar") or item.get("keyPoints") or []
            kp_en_raw = item.get("keyPointsEn") or item.get("key_points_en") or item.get("keyPoints") or []
            parsed_kp_ar = [clean_str(x, max_len=240) for x in kp_ar_raw[:6] if clean_str(x)] if isinstance(kp_ar_raw, list) else []
            parsed_kp_en = [clean_str(x, max_len=240) for x in kp_en_raw[:6] if clean_str(x)] if isinstance(kp_en_raw, list) else []
            if is_en_mode:
                kp_en = parsed_kp_en or parsed_kp_ar
                kp_ar = list(kp_en)
            elif is_ar_mode:
                kp_ar = parsed_kp_ar or parsed_kp_en
                kp_en = list(kp_ar)
            else:
                kp_ar = parsed_kp_ar or parsed_kp_en
                kp_en = parsed_kp_en or list(kp_ar)

            raw_ex_ar = clean_str(
                item.get("exampleOrAnalogyAr") or item.get("example_ar") or item.get("example"),
                max_len=600,
            ) or None
            raw_ex_en = clean_str(
                item.get("exampleOrAnalogyEn") or item.get("example_en") or item.get("example"),
                max_len=600,
            ) or None
            if is_en_mode:
                ex_en = raw_ex_en or raw_ex_ar
                ex_ar = ex_en
            elif is_ar_mode:
                ex_ar = raw_ex_ar or raw_ex_en
                ex_en = ex_ar
            else:
                ex_ar = raw_ex_ar or raw_ex_en
                ex_en = raw_ex_en or ex_ar

            sections.append(
                ExplanationSectionItem(
                    id=f"exp-sec-{len(sections) + 1}",
                    titleAr=title_ar,
                    titleEn=title_en,
                    startSeconds=start_secs,
                    timestamp=format_seconds(start_secs),
                    explanationAr=exp_ar,
                    explanationEn=exp_en,
                    keyPointsAr=kp_ar,
                    keyPointsEn=kp_en,
                    exampleOrAnalogyAr=ex_ar,
                    exampleOrAnalogyEn=ex_en,
                )
            )

    # Deterministic fallback grounded directly in transcript segments if LLM JSON was empty
    if not sections and segments:
        step = max(1, len(segments) // min(5, len(segments)))
        for idx in range(0, len(segments), step):
            chunk_segs = segments[idx : idx + step]
            combined = clean_str(" ".join(s.text for s in chunk_segs), max_len=1200)
            if not combined:
                continue
            first_seg = chunk_segs[0]
            heading = clean_str(re.split(r"[،,.!?؟\n]", combined)[0], max_len=95) or (
                f"Part {len(sections) + 1}" if is_en_mode or lang != "ar" else f"الجزء {len(sections) + 1}"
            )
            sections.append(
                ExplanationSectionItem(
                    id=f"exp-sec-{len(sections) + 1}",
                    titleAr=heading,
                    titleEn=heading,
                    startSeconds=first_seg.start_seconds,
                    timestamp=format_seconds(first_seg.start_seconds),
                    explanationAr=combined,
                    explanationEn=combined,
                    keyPointsAr=[],
                    keyPointsEn=[],
                )
            )
            if len(sections) >= 6:
                break

    key_terms: list[KeyTermItem] = []
    raw_terms = data.get("keyTerms") or data.get("key_terms") or data.get("glossary") or []
    if isinstance(raw_terms, list):
        seen_terms: set[str] = set()
        for item in raw_terms[:12]:
            if not isinstance(item, dict):
                continue
            raw_term_ar = clean_str(item.get("termAr") or item.get("term_ar") or item.get("term"), max_len=120)
            raw_term_en = clean_str(item.get("termEn") or item.get("term_en") or item.get("term"), max_len=120) or None
            raw_meaning_ar = clean_str(
                item.get("meaningAr") or item.get("meaning_ar") or item.get("meaning") or item.get("definition"),
                max_len=400,
            )
            raw_meaning_en = clean_str(
                item.get("meaningEn") or item.get("meaning_en") or item.get("meaning") or item.get("definition"),
                max_len=400,
            ) or None

            if is_en_mode:
                term_en = raw_term_en or raw_term_ar
                term_ar = term_en
                meaning_en = raw_meaning_en or raw_meaning_ar
                meaning_ar = meaning_en
            elif is_ar_mode:
                term_ar = raw_term_ar or (raw_term_en or "")
                # Pure Arabic mode intentionally omits English term badges
                term_en = None
                meaning_ar = raw_meaning_ar or (raw_meaning_en or "")
                meaning_en = meaning_ar
            else:
                term_ar = raw_term_ar or (raw_term_en or "")
                term_en = raw_term_en if (raw_term_en and raw_term_en.lower() != term_ar.lower()) else None
                meaning_ar = raw_meaning_ar or (raw_meaning_en or "")
                meaning_en = raw_meaning_en or meaning_ar

            if not term_ar or not meaning_ar:
                continue
            key_norm = term_ar.lower()
            if key_norm in seen_terms:
                continue
            seen_terms.add(key_norm)
            key_terms.append(
                KeyTermItem(
                    termAr=term_ar,
                    termEn=term_en,
                    meaningAr=meaning_ar,
                    meaningEn=meaning_en,
                )
            )

    raw_tips_ar = data.get("examTipsAr") or data.get("exam_tips_ar") or data.get("examTips") or []
    raw_tips_en = data.get("examTipsEn") or data.get("exam_tips_en") or data.get("examTips") or []
    parsed_tips_ar = [clean_str(x, max_len=280) for x in raw_tips_ar[:6] if clean_str(x)] if isinstance(raw_tips_ar, list) else []
    parsed_tips_en = [clean_str(x, max_len=280) for x in raw_tips_en[:6] if clean_str(x)] if isinstance(raw_tips_en, list) else []
    if is_en_mode:
        exam_tips_en = parsed_tips_en or parsed_tips_ar
        exam_tips_ar = list(exam_tips_en)
    elif is_ar_mode:
        exam_tips_ar = parsed_tips_ar or parsed_tips_en
        exam_tips_en = list(exam_tips_ar)
    else:
        exam_tips_ar = parsed_tips_ar or parsed_tips_en
        exam_tips_en = parsed_tips_en or list(exam_tips_ar)

    raw_takeaway_ar = clean_str(
        data.get("takeawaySummaryAr") or data.get("takeaway_summary_ar") or data.get("takeaway"),
        max_len=650,
    )
    raw_takeaway_en = clean_str(
        data.get("takeawaySummaryEn") or data.get("takeaway_summary_en") or data.get("takeaway"),
        max_len=650,
    )
    if is_en_mode:
        takeaway_en = raw_takeaway_en or raw_takeaway_ar
        takeaway_ar = takeaway_en
    elif is_ar_mode:
        takeaway_ar = raw_takeaway_ar or raw_takeaway_en
        takeaway_en = takeaway_ar
    else:
        takeaway_ar = raw_takeaway_ar or raw_takeaway_en
        takeaway_en = raw_takeaway_en or takeaway_ar

    if not overview_ar and not overview_en:
        fallback_topic = (
            clean_str(lesson_title, max_len=100)
            if lesson_title and not is_generic_filename_title(lesson_title)
            else derive_topic_title_from_segments(segments, "en" if is_en_mode else lang)
        ) or ("this lecture" if is_en_mode else "هذه الحصة")
        if is_en_mode:
            overview_en = f"Structured study explanation of {fallback_topic}."
            overview_ar = overview_en
        else:
            overview_ar = (
                f"شرح مبسّط ومنظّم لمحتوى «{fallback_topic}» يوضح الأفكار الأساسية والتفاصيل العملية خطوة بخطوة."
                if is_ar_mode or lang == "ar"
                else f"Structured study explanation of {fallback_topic}."
            )
            overview_en = overview_ar
    if not overview_ar:
        overview_ar = overview_en
    if not overview_en:
        overview_en = overview_ar
    if not takeaway_ar:
        takeaway_ar = overview_ar
    if not takeaway_en:
        takeaway_en = overview_en

    return LectureExplanation(
        languageMode=language_mode,
        overviewAr=overview_ar,
        overviewEn=overview_en,
        sections=sections,
        keyTerms=key_terms,
        examTipsAr=exam_tips_ar,
        examTipsEn=exam_tips_en,
        takeawaySummaryAr=takeaway_ar,
        takeawaySummaryEn=takeaway_en,
    )


ProgressCallback = Callable[[int, str], None]


class LlmAnalysisEngine:
    """VRAM-coordinated local Qwen3-4B-Instruct 4-bit NF4 engine (with Qwen2.5-3B fallback)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        configure_runtime_paths(
            hf_home=self.settings.hf_home,
            temp_dir=self.settings.ai_temp_dir,
        )
        self._model_lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._active_model_id: str = self.settings.llm_model
        self._device: str = "cpu"
        self._quantization: str = "4bit"
        self._load_error: str | None = None

        get_gpu_coordinator().register("llm", self.release_gpu)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    @property
    def quantization(self) -> str:
        return self._quantization

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def release_gpu(self) -> bool:
        """Unload LLM weights cleanly when STT needs the GPU."""
        with self._model_lock:
            released = False
            if self._model is not None:
                del self._model
                self._model = None
                released = True
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
                released = True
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
                get_gpu_coordinator().mark_released("llm")
            return released

    def _ensure_loaded(self) -> tuple[object, object]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        with self._model_lock:
            if self._model is not None and self._tokenizer is not None:
                return self._model, self._tokenizer

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            configure_runtime_paths(
                hf_home=self.settings.hf_home,
                temp_dir=self.settings.ai_temp_dir,
            )

            started = time.perf_counter()
            candidate_models = [self.settings.llm_model]
            if self.settings.llm_fallback_model and self.settings.llm_fallback_model != self.settings.llm_model:
                candidate_models.append(self.settings.llm_fallback_model)

            use_cuda = self.settings.llm_device in ("auto", "cuda") and torch.cuda.is_available()
            last_exc: Exception | None = None

            for model_id in candidate_models:
                try:
                    logger.info("Loading local LLM '%s' (cuda=%s)...", model_id, use_cuda)
                    tokenizer = AutoTokenizer.from_pretrained(model_id)

                    if use_cuda:
                        free_b, _ = torch.cuda.mem_get_info(0)
                        free_mib = free_b / (1024 * 1024)
                        logger.info("CUDA free VRAM before LLM load: %.0f MiB", free_mib)

                        is_prequantized = "bnb-4bit" in model_id.lower() or "bnb-8bit" in model_id.lower()
                        if is_prequantized and free_mib >= 2200:
                            model = AutoModelForCausalLM.from_pretrained(
                                model_id,
                                device_map={"": 0},
                            )
                            self._device = "cuda"
                            self._quantization = "nf4-4bit"
                        elif self.settings.llm_quantization == "4bit" and free_mib >= 2400:
                            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                            bnb = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=compute_dtype,
                                bnb_4bit_use_double_quant=True,
                            )
                            model = AutoModelForCausalLM.from_pretrained(
                                model_id,
                                quantization_config=bnb,
                                device_map={"": 0},
                            )
                            self._device = "cuda"
                            self._quantization = "nf4-4bit"
                        elif free_mib >= 2400:
                            bnb = BitsAndBytesConfig(load_in_8bit=True)
                            model = AutoModelForCausalLM.from_pretrained(
                                model_id,
                                quantization_config=bnb,
                                device_map={"": 0},
                            )
                            self._device = "cuda"
                            self._quantization = "int8"
                        else:
                            logger.warning("Low GPU VRAM (%.0f MiB); loading LLM on CPU.", free_mib)
                            model = AutoModelForCausalLM.from_pretrained(
                                model_id,
                                dtype=torch.float32,
                                device_map="cpu",
                            )
                            self._device = "cpu"
                            self._quantization = "float32"
                    else:
                        model = AutoModelForCausalLM.from_pretrained(
                            model_id,
                            dtype=torch.float32,
                            device_map="cpu",
                        )
                        self._device = "cpu"
                        self._quantization = "float32"

                    model.eval()
                    self._model = model
                    self._tokenizer = tokenizer
                    self._active_model_id = model_id
                    self._load_error = None
                    logger.info(
                        "LLM '%s' ready in %.2fs (device=%s, quant=%s)",
                        model_id,
                        time.perf_counter() - started,
                        self._device,
                        self._quantization,
                    )
                    return self._model, self._tokenizer
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Failed to load LLM '%s' (%s); trying fallback if available.", model_id, exc)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            self._load_error = str(last_exc) if last_exc else "Failed to load local LLM."
            raise RuntimeError(self._load_error) from last_exc

    def _generate_json(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 1200) -> dict | list | None:
        import torch

        model, tokenizer = self._ensure_loaded()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer([prompt_text], return_tensors="pt")
        target_device = "cuda:0" if self._device == "cuda" else "cpu"
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=min(max_new_tokens, self.settings.llm_max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
        decoded = THINK_BLOCK_RE.sub("", decoded).strip()
        return extract_json_payload(decoded)

    def _build_context_header(
        self,
        req: AnalysisJobCreateRequest,
        source_lang: str,
        mode: ExplanationLanguageMode,
    ) -> str:
        # Deliberately omit Subject/Grade metadata so off-subject or casual recordings
        # NEVER hallucinate unrelated textbook content (e.g., Biology microbes).
        parts = []
        if req.duration_seconds > 0:
            parts.append(f"Duration: {format_seconds(req.duration_seconds)} ({req.duration_seconds}s)")
        mode_desc = {
            "ar": "100% Pure Arabic ONLY (translate all foreign sentences/terms into Arabic)",
            "mix": "Authentic Source Mix (KEEP exact language mix as in source; NEVER translate English subject-matter/examples being taught)",
            "en": "100% Pure English ONLY (translate all Arabic explanations into fluent English)",
        }[mode]
        parts.append(f"Source Spoken Language: {source_lang}")
        parts.append(f"Requested Output Mode: {mode_desc}")
        return " | ".join(parts)

    def analyze(
        self,
        req: AnalysisJobCreateRequest,
        *,
        progress_cb: ProgressCallback | None = None,
    ) -> AnalysisResult:
        started = time.perf_counter()
        segments = prepare_segments(req.segments, req.raw_text)
        mistakes = list(req.mistakes or [])
        if not segments and not mistakes:
            raise ValueError("No transcript segments, document text, or student mistakes provided for analysis.")

        transcript_text = build_condensed_transcript(segments, max_chars=self.settings.llm_max_input_chars) if segments else ""
        mistakes_text = build_mistakes_context(mistakes) if mistakes else ""
        source_lang = detect_primary_language(transcript_text or mistakes_text, None)
        mode = resolve_explanation_mode(req.language, req.explanation_language)
        lang = "en" if mode == "en" else ("ar" if mode == "ar" else source_lang)
        context_header = self._build_context_header(req, source_lang, mode)
        tasks = list(dict.fromkeys(req.tasks))

        chapters: list[ChapterItem] = []
        concept_graph: ConceptGraphNode | None = None
        quiz_questions: list[QuizQuestionItem] = []
        polished_segments: list[AnalysisSegmentInput] = []
        explanation: LectureExplanation | None = None
        summary_ar: str | None = None
        summary_en: str | None = None
        coach_report: StudentCoachReport | None = None

        if mode == "ar":
            system_prompt = (
                "أنت محرك تحليل ذكي فائق الدقة (Motafawweq AI). "
                "مهمتك استخراج البيانات من النص المفرّغ الفعلي فقط بنسبة تطابق 100%.\n"
                "قواعد صارمة لا يجوز مخالفتها:\n"
                "1. التزم حصرياً بما قيل فعلياً في النص المفرّغ. ممنوع تماماً اختراع أي معلومة أو موضوع أو مادة دراسية غير مذكورة صراحة في النص.\n"
                "2. وضع اللغة المطلوب هو (عربي بالكامل 100%): اكتب كل المخرجات باللغة العربية الفصحى السلسة فقط، وترجم أي جمل أو مصطلحات إنجليزية أو أجنبية إلى العربية الواضحة بدون ترك نص إنجليزي غير مترجم.\n"
                "3. استخدم فقط التوقيتات الحقيقية [MM:SS] الموجودة في النص.\n"
                "4. أخرج JSON صالح فقط بدون أي نص أو شرح خارجه."
            )
        elif mode == "en":
            system_prompt = (
                "You are Motafawweq AI, a strictly faithful transcript analysis engine. "
                "Your sole source of truth is the actual spoken transcript provided by the user.\n"
                "STRICT RULES:\n"
                "1. Extract ONLY topics, facts, actions, and details EXPLICITLY present in the transcript. "
                "NEVER invent school subjects, textbook facts, or anything not present in the source.\n"
                "2. REQUIRED OUTPUT LANGUAGE MODE = 100% PURE ENGLISH ONLY: Write EVERY output field in clear, fluent academic English. "
                "Translate ALL Arabic explanations, headings, examples, definitions, and questions into natural English. Do NOT output Arabic script.\n"
                "3. Use ONLY real [MM:SS] timestamps present in the transcript.\n"
                "4. Output STRICTLY VALID JSON only, with no prose or markdown outside JSON."
            )
        elif source_lang == "ar":
            system_prompt = (
                "أنت محرك تحليل ذكي فائق الدقة (Motafawweq AI). "
                "مهمتك استخراج البيانات من النص المفرّغ الفعلي فقط بنسبة تطابق 100%.\n"
                "قواعد صارمة لا يجوز مخالفتها:\n"
                "1. التزم حصرياً بما قيل فعلياً في النص المفرّغ. ممنوع تماماً اختراع أي معلومة أو موضوع أو مادة دراسية غير مذكورة صراحة في النص.\n"
                "2. وضع اللغة المطلوب هو (ميكس — مطابق للمصدر بالضبط): حافظ على نفس خليط اللغات الموجود في المصدر حرفياً! "
                "إذا كان المعلم يشرح درس لغة إنجليزية (قواعد، كلمات، جمل، أمثلة، نصوص) أو مصطلحات علمية/برمجية بالإنجليزية وسط كلامه العربي، "
                "ممنوع تماماً ترجمة الأجزاء الإنجليزية إلى العربية لأنها هي مادة الشرح نفسها — اترك الإنجليزية كما هي حرفياً واكتب الشرح المحيط بها بالعربية كما في المصدر.\n"
                "3. استخدم فقط التوقيتات الحقيقية [MM:SS] الموجودة في النص.\n"
                "4. أخرج JSON صالح فقط بدون أي نص أو شرح خارجه."
            )
        else:
            system_prompt = (
                "You are Motafawweq AI, a strictly faithful transcript analysis engine. "
                "Your sole source of truth is the actual spoken transcript provided by the user.\n"
                "STRICT RULES:\n"
                "1. Extract ONLY topics, facts, actions, and details EXPLICITLY SPOKEN in the transcript. "
                "NEVER invent school subjects, textbook facts, or anything not said by the speaker.\n"
                "2. REQUIRED OUTPUT LANGUAGE MODE = AUTHENTIC SOURCE MIX: Preserve the EXACT language(s) used in the source verbatim! "
                "Keep English passages, grammar rules, vocabulary, examples, code, and terms untranslated in English, and preserve any Arabic commentary naturally as in the source.\n"
                "3. Use ONLY real [MM:SS] timestamps present in the transcript.\n"
                "4. Output STRICTLY VALID JSON only, with no prose or markdown outside JSON."
            )

        # Persistent SHA-256 Deduplication Cache: repeat requests for identical lesson/photo/mistakes use 0 tokens!
        from app.services.ai_cache import get_ai_cache, hash_text_key

        ai_cache = get_ai_cache() if self.settings is get_settings() else None
        raw_full_text_digest = hash_text_key(
            *(getattr(seg, "text", "") for seg in (req.segments or [])),
            getattr(req, "raw_text", None) or "",
        )
        cache_key = hash_text_key(
            "v3.3-scoped",
            mode,
            source_lang,
            sorted(tasks),
            int(req.quiz_count or self.settings.llm_default_quiz_count),
            (req.title or "").strip(),
            (req.subject or "").strip(),
            (req.grade or "").strip(),
            raw_full_text_digest,
            transcript_text,
            mistakes_text,
        )
        if ai_cache is not None and ai_cache.enabled and self.settings.use_cloud:
            cached_result = ai_cache.get("analysis", cache_key)
            if isinstance(cached_result, dict):
                try:
                    if progress_cb:
                        progress_cb(99, "post_processing")
                    hydrated = AnalysisResult.model_validate(cached_result)
                    hydrated.processing_seconds = round(time.perf_counter() - started, 3)
                    return hydrated
                except Exception:
                    pass

        # Acquire GPU slot ONLY when running locally; Cloud Free Router (5 providers + multi-key pool) uses 0 MB GPU VRAM!
        from app.services.cloud_router import CloudAiRouter, get_cloud_router

        cloud_router = (
            get_cloud_router()
            if self.settings is get_settings()
            else CloudAiRouter(self.settings)
        )
        strict_cloud = self.settings.ai_provider in ("cloud", "gemini", "groq", "openrouter", "cerebras", "nvidia")
        if strict_cloud and not cloud_router.configured_providers():
            raise RuntimeError(
                f"AI_PROVIDER={self.settings.ai_provider} requires at least one cloud API key "
                "(GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY, or NVIDIA_API_KEY) "
                "in Motafawweq-ai/.env."
            )

        use_cloud_router = cloud_router.is_active
        configured_cloud = cloud_router.configured_providers()
        primary_cloud_name = configured_cloud[0] if configured_cloud else "gemini"
        if use_cloud_router:
            model_by_provider = {
                "gemini": f"Gemini ({self.settings.gemini_model})",
                "groq": f"Groq ({self.settings.groq_model})",
                "openrouter": f"OpenRouter ({self.settings.openrouter_model})",
                "cerebras": f"Cerebras ({self.settings.cerebras_model})",
                "nvidia": f"NVIDIA NIM ({self.settings.nvidia_model})",
            }
            active_model_label = model_by_provider.get(primary_cloud_name, f"Gemini ({self.settings.gemini_model})")
        else:
            active_model_label = self.settings.llm_model
        active_device_label = "cloud" if use_cloud_router else self._device
        active_quant_label = "free-cloud-router" if use_cloud_router else self._quantization

        if use_cloud_router and segments:
            transcript_text = build_condensed_transcript(segments, max_chars=self.settings.gemini_max_input_chars)

        def _invoke_json(
            sys_prompt: str,
            usr_prompt: str,
            *,
            max_new_tokens: int = 1200,
            prefer_pro: bool = False,
        ) -> dict | list | None:
            nonlocal use_cloud_router, active_model_label, active_device_label, active_quant_label
            if use_cloud_router:
                try:
                    cloud_tokens = min(
                        max(max_new_tokens * 2, 2048),
                        self.settings.gemini_max_output_tokens,
                    )
                    parsed, model_label, _provider = cloud_router.generate_json(
                        sys_prompt,
                        usr_prompt,
                        prefer_pro=prefer_pro,
                        max_output_tokens=cloud_tokens,
                    )
                    active_model_label = model_label
                    active_device_label = "cloud"
                    active_quant_label = "free-cloud-router"
                    return parsed
                except Exception as exc:
                    if strict_cloud and not self.settings.gemini_allow_local_fallback:
                        raise
                    logger.warning("Free cloud AI router LLM failed (%s); falling back to local GPU LLM.", exc)
                    use_cloud_router = False

            with get_gpu_coordinator().acquire("llm"):
                self._ensure_loaded()
                active_model_label = self._active_model_id or self.settings.llm_model
                active_device_label = self._device
                active_quant_label = self._quantization
                return self._generate_json(sys_prompt, usr_prompt, max_new_tokens=max_new_tokens)

        from contextlib import nullcontext

        gpu_ctx = nullcontext() if use_cloud_router else get_gpu_coordinator().acquire("llm")
        with gpu_ctx:
            if not use_cloud_router:
                if progress_cb:
                    progress_cb(12, "loading_llm")
                self._ensure_loaded()
                active_model_label = self._active_model_id or self.settings.llm_model
                active_device_label = self._device
                active_quant_label = self._quantization
            elif progress_cb:
                progress_cb(14, "loading_llm")

            completed_steps = 0
            total_steps = max(1, len(tasks))

            def _step_progress(stage: str, offset: float = 0.2) -> None:
                if progress_cb:
                    pct = min(94, 18 + int(((completed_steps + offset) / total_steps) * 74))
                    progress_cb(pct, stage)

            # 0. Arabic/Bilingual ASR Proofreading & Accuracy Correction (Generative Error Correction)
            if segments and "polish_transcript" in tasks:
                _step_progress("polishing_transcript")
                batch_size = 20 if use_cloud_router else 8
                max_polish_segments = 160 if use_cloud_router else 48
                to_polish = segments[:max_polish_segments]
                remainder = segments[max_polish_segments:]
                polished_acc: list[AnalysisSegmentInput] = []

                topic_hint = " | ".join(
                    p for p in (clean_str(req.title, 120), clean_str(req.subject, 80), clean_str(req.grade, 80)) if p
                )

                # Always proofread in the ACTUAL spoken source language — NEVER translate the underlying transcript!
                polish_system_prompt = (
                    "You are an exact bilingual ASR proofreader. Fix ONLY spelling, phonetic typos, punctuation, and casing "
                    "while preserving the EXACT spoken language(s) and code-switching verbatim. NEVER translate. Output STRICTLY VALID JSON."
                )
                for b_start in range(0, len(to_polish), batch_size):
                    batch = to_polish[b_start : b_start + batch_size]
                    numbered_lines = "\n".join(
                        f'[{i}] ({s.timestamp or format_seconds(s.start_seconds)}): {s.text}'
                        for i, s in enumerate(batch, start=1)
                    )
                    if source_lang == "ar":
                        polish_prompt = (
                            (f"سياق الحصة (للمساعدة في تصحيح المصطلحات فقط): {topic_hint}\n\n" if topic_hint else "")
                            + f'فقرات التفريغ الصوتي الخام (ASR):\n"""\n{numbered_lines}\n"""\n\n'
                            "مهمتك: تصحيح أخطاء التفريغ الصوتي الإملائية والصوتية فقط بدقة عالية جداً مع الحفاظ على نفس اللغات المنطوقة بالضبط (بدون ترجمة).\n"
                            "أرجع JSON object صالح فقط بهذا الهيكل:\n"
                            '{"segments": [{"index": 1, "text": "<النص المصحّح للفقرة 1>"}]}\n\n'
                            "قواعد صارمة:\n"
                            "1. صحّح الكلمات العربية المسموعة خطأ صوتياً (مثل: سامو عليكم -> السلام عليكم، البلاستيده -> البلاستيدة، الهمزات والتاء المربوطة، الكلمات المقطوعة أو الملتصقة).\n"
                            "2. أضف علامات الترقيم المناسبة (، . ؟ :) لجعل القراءة مريحة.\n"
                            "3. اكتب الكلمات والجمل والمصطلحات الإنجليزية بدقة باللاتينية كما نُطقت بدون ترجمتها.\n"
                            "4. ممنوع حذف معلومات أو إضافة جمل جديدة غير موجودة في الكلام الأصلي، وحافظ على نفس عدد الفقرات وترقيمها بالضبط."
                        )
                    else:
                        polish_prompt = (
                            (f"Lecture context (terminology hint only): {topic_hint}\n\n" if topic_hint else "")
                            + f'Raw ASR transcript segments:\n"""\n{numbered_lines}\n"""\n\n'
                            "Fix ONLY ASR phonetic typos, spelling, casing of technical terms, and punctuation without translating or altering meaning.\n"
                            'Return STRICTLY VALID JSON: {"segments": [{"index": 1, "text": "<corrected text>"}]}\n'
                            "Keep the exact same number of segments and index numbering."
                        )

                    batch_tokens = min(self.settings.llm_max_new_tokens, max(900, sum(len(s.text) for s in batch) * 2))
                    polish_payload = _invoke_json(polish_system_prompt, polish_prompt, max_new_tokens=batch_tokens)
                    polished_acc.extend(normalize_polished_batch(polish_payload, batch))

                polished_segments = [*polished_acc, *remainder]
                # Feed the cleaner, proofread transcript into every downstream task (explanation, mind map, quiz)!
                segments = polished_segments
                max_ctx = self.settings.gemini_max_input_chars if use_cloud_router else self.settings.llm_max_input_chars
                transcript_text = build_condensed_transcript(segments, max_chars=max_ctx)
                completed_steps += 1

            # 1. Full AI Private-Tutor Lecture Explanation ("الشرح الذكي المفصّل للحصة")
            if segments and "explanation" in tasks:
                _step_progress("generating_explanation")
                exp_max_tokens = self.settings.gemini_max_output_tokens if use_cloud_router else min(self.settings.llm_max_new_tokens, 3200)
                if mode == "ar":
                    tutor_system = (
                        "أنت معلم خصوصي عربي خبير ومتمكن في منصة متفوق (Motafawweq AI — بمستوى Google NotebookLM). "
                        "مهمتك أن **تشرح المحاضرة أو الحصة للطالب شرحاً تعليمياً وافياً وعميقاً ومبسّطاً ومنظماً باللغة العربية الخالصة 100%** "
                        "بناءً على محتوى النص المفرّغ الفعلي فقط — وليس مجرد نسخ الكلام أو اختصاره في سطرين!\n"
                        "قواعد صارمة جداً لوضع (عربي بالكامل):\n"
                        "1. التزم 100% بالموضوعات والمفاهيم الواردة فعلياً في النص ولا تخترع مواد دراسية غير مذكورة.\n"
                        "2. اكتب كل شيء باللغة العربية الفصحى الواضحة والسلسة 100% فقط — ترجم كل الجمل والعناوين والأمثلة والمصطلحات الإنجليزية أو الأجنبية إلى معانيها العربية الواضحة ولا تترك كلمات أو جمل إنجليزية أو أقواس إنجليزية في الشرح.\n"
                        "3. استخدم التوقيتات الحقيقية [MM:SS] الموجودة في النص.\n"
                        "4. أخرج JSON object واحد صالح فقط بدون أي نص خارجه."
                    )
                    explain_prompt = (
                        f"معلومات الحصة: {context_header}\n\n"
                        f'النص الكامل المفرّغ للحصة (مصدرك الأساسي):\n"""\n{transcript_text}\n"""\n\n'
                        "اشرح هذه الحصة للطالب بالكامل **باللغة العربية الخالصة فقط (بدون أي إنجليزية)** بأسلوب معلم خبير بحيث يفهمها فهماً عميقاً دون الحاجة لإعادة سماعها كاملة.\n"
                        "أرجع JSON object صالح فقط بهذا الهيكل:\n"
                        "{\n"
                        '  "overviewAr": "<تمهيد عربي خالص وشيّق في 2-3 جمل يشرح للطالب فكرة الحصة الأساسية وأهميتها>",\n'
                        '  "sections": [\n'
                        "    {\n"
                        '      "titleAr": "<عنوان المحور بالعربية الخالصة>",\n'
                        '      "timestamp": "00:00",\n'
                        '      "explanationAr": "<شرح تفصيلي ووافٍ بالعربية الخالصة لهذا المحور يشرح كيف ولماذا يعمل المفهوم خطوة بخطوة (3 إلى 6 جمل غنية بالشرح)>",\n'
                        '      "keyPointsAr": ["<نقطة أساسية 1 بالعربية>", "<نقطة أساسية 2 بالعربية>"],\n'
                        '      "exampleOrAnalogyAr": "<مثال توضيحي أو تشبيه مقرب للفهم بالعربية الخالصة>"\n'
                        "    }\n"
                        "  ],\n"
                        '  "keyTerms": [\n'
                        '    {"termAr": "<المصطلح أو القانون مترجماً للعربية بالكامل>", "meaningAr": "<معناه بالعربية ببساطة ووضوح>"}\n'
                        "  ],\n"
                        '  "examTipsAr": ["<نقطة هامة متوقعة في الامتحان بالعربية>", "<نصيحة مراجعة 2 بالعربية>"],\n'
                        '  "takeawaySummaryAr": "<خلاصة سريعة مركزة بالعربية الخالصة لمراجعة الحصة كلها قبل الامتحان في 2-3 جمل>"\n'
                        "}\n"
                        "قواعد إلزامية: قسّم الحصة إلى 2 حتى 8 محاور شرح متسلسلة زمنياً، وترجم كل محتوى أجنبي لعربية فصحى سلسة بدون ترك أي جملة أو مصطلح إنجليزي غير مترجم."
                    )
                elif mode == "en":
                    tutor_system = (
                        "You are an expert private tutor on Motafawweq AI (Google NotebookLM quality). "
                        "Your job is to TEACH and EXPLAIN the entire lecture clearly, deeply, and systematically in **100% PURE ACADEMIC ENGLISH ONLY** "
                        "based strictly on the provided transcript — not merely copy or compress it.\n"
                        "STRICT RULES FOR PURE ENGLISH MODE:\n"
                        "1. Stay 100% faithful to the actual topics, facts, and concepts in the transcript. NEVER invent unrelated subjects.\n"
                        "2. Write EVERY SINGLE FIELD in 100% pure, fluent, natural English. Translate ALL Arabic explanations, concepts, examples, definitions, "
                        "and exam tips into crisp English. DO NOT output any Arabic characters anywhere in the JSON.\n"
                        "3. Use ONLY real [MM:SS] timestamps present in the transcript.\n"
                        "4. Return STRICTLY VALID JSON only with no prose or markdown outside JSON."
                    )
                    explain_prompt = (
                        f"Lecture info: {context_header}\n\n"
                        f'Full lecture transcript (your ONLY source):\n"""\n{transcript_text}\n"""\n\n'
                        "Teach and explain this entire lecture thoroughly in **100% PURE ENGLISH ONLY** (no Arabic script anywhere) "
                        "so a student deeply understands every concept step by step.\n"
                        "Return STRICTLY VALID JSON with this exact schema:\n"
                        "{\n"
                        '  "overviewEn": "<Engaging 2-3 sentence pure-English overview of the lecture core idea and importance>",\n'
                        '  "sections": [\n'
                        "    {\n"
                        '      "titleEn": "<Clear pure-English section title>",\n'
                        '      "timestamp": "00:00",\n'
                        '      "explanationEn": "<Rich, thorough step-by-step explanation in pure English (3 to 6 detailed sentences explaining how and why)>",\n'
                        '      "keyPointsEn": ["<Key takeaway 1 in pure English>", "<Key takeaway 2 in pure English>"],\n'
                        '      "exampleOrAnalogyEn": "<Clarifying real-world example, analogy, rule, or formula in pure English>"\n'
                        "    }\n"
                        "  ],\n"
                        '  "keyTerms": [\n'
                        '    {"termEn": "<Key term, concept, or law in English>", "meaningEn": "<Clear, concise definition in pure English>"}\n'
                        "  ],\n"
                        '  "examTipsEn": ["<High-yield exam tip or common pitfall in pure English>"],\n'
                        '  "takeawaySummaryEn": "<Concise 2-3 sentence revision wrap-up in pure English>"\n'
                        "}\n"
                        "Rules: Divide into 2 to 8 chronological sections based strictly on the transcript. Every word must be in clear English."
                    )
                else:
                    # mode == "mix": Preserve the EXACT language mix of the source!
                    if source_lang == "ar":
                        tutor_system = (
                            "أنت معلم خصوصي خبير في منصة متفوق (Motafawweq AI — بمستوى Google NotebookLM). "
                            "مهمتك أن **تشرح المحاضرة أو الحصة للطالب شرحاً تعليمياً وافياً وعميقاً ومنظماً مع الحفاظ الحرفي 100% على خليط اللغات الموجود في المصدر**!\n"
                            "قواعد ذهبية صارمة لوضع (ميكس — كما في المصدر بالضبط):\n"
                            "1. التزم 100% بالموضوعات والمفاهيم الواردة فعلياً في النص ولا تخترع مواد دراسية غير مذكورة.\n"
                            "2. **ممنوع تماماً ترجمة الأجزاء الإنجليزية أو الأجنبية التي هي جزء من مادة الشرح!** "
                            "مثال مهم: إذا كان المعلم يشرح درس لغة إنجليزية (قواعد مثل Present Perfect أو Conditionals، كلمات، تعبيرات، جمل أمثلة، قطع قراءة، محادثات) أو برمجة أو مصطلحات علمية بالإنجليزية وسط شرحه العربي، "
                            "**اترك كل الجمل والكلمات والقواعد والأمثلة والمصطلحات الإنجليزية كما هي حرفياً بالإنجليزية بدون ترجمتها للعربية لأنها هي موضوع الشرح نفسه!** "
                            "واكتب الشرح والتوضيح المحيط بها بالعربية السلسة تماماً كما يشرح المعلم في المصدر.\n"
                            "3. إذا احتوى النص على لغة فرنسية أو ألمانية أو أي لغة أخرى يتم تدريسها، اتركها هي أيضاً كما هي في المصدر بدون ترجمتها عنوة.\n"
                            "4. استخدم التوقيتات الحقيقية [MM:SS] الموجودة في النص.\n"
                            "5. أخرج JSON object واحد صالح فقط بدون أي نص خارجه."
                        )
                        explain_prompt = (
                            f"معلومات الحصة: {context_header}\n\n"
                            f'النص الكامل المفرّغ للحصة (مصدرك الأساسي):\n"""\n{transcript_text}\n"""\n\n'
                            "اشرح هذه الحصة للطالب بأسلوب معلم خبير **مع الحفاظ التام على نفس خليط اللغات كما في المصدر بالضبط** "
                            "(لا تترجم الجمل أو القواعد أو الكلمات أو الأمثلة الإنجليزية التي يشرحها المعلم — أبقِها إنجليزية كما هي واشرحها بالعربية كما في المصدر!).\n"
                            "أرجع JSON object صالح فقط بهذا الهيكل:\n"
                            "{\n"
                            '  "overviewAr": "<تمهيد شيّق في 2-3 جمل بنفس أسلوب ولغة المصدر (مع إبقاء المصطلحات/العناوين الإنجليزية كما هي)>",\n'
                            '  "sections": [\n'
                            "    {\n"
                            '      "titleAr": "<عنوان المحور بنفس خليط لغات المصدر>",\n'
                            '      "timestamp": "00:00",\n'
                            '      "explanationAr": "<شرح تفصيلي ووافٍ بنفس خليط اللغات في المصدر: الشرح بالعربية مع إبقاء كل الكلمات والجمل والقواعد والأمثلة والمصطلحات الإنجليزية حرفياً بالإنجليزية بدون ترجمة>",\n'
                            '      "keyPointsAr": ["<نقطة أساسية 1 مع إبقاء الأجزاء الإنجليزية كما هي>", "<نقطة أساسية 2>"],\n'
                            '      "exampleOrAnalogyAr": "<المثال أو الجملة الإنجليزية أو القاعدة أو المعادلة كما وردت في المصدر حرفياً مع توضيحها>"\n'
                            "    }\n"
                            "  ],\n"
                            '  "keyTerms": [\n'
                            '    {"termAr": "<المصطلح أو القاعدة أو الكلمة كما وردت في المصدر>", "termEn": "<الصيغة الإنجليزية إن وُجدت وكانت مختلفة عن termAr>", "meaningAr": "<شرح المعنى أو الاستخدام ببساطة مع الحفاظ على الأمثلة الإنجليزية كما هي>"}\n'
                            "  ],\n"
                            '  "examTipsAr": ["<نقطة هامة جداً متوقعة في الامتحان مع إبقاء الصيغ/الأمثلة الإنجليزية كما هي>"],\n'
                            '  "takeawaySummaryAr": "<خلاصة سريعة مركزة لمراجعة الحصة كلها في 2-3 جمل بنفس لغة المصدر>"\n'
                            "}\n"
                            "قواعد: قسّم الحصة إلى 2 حتى 8 محاور شرح متسلسلة زمنياً، وحافظ على خليط اللغات في المصدر بأمانة تامة بدون ترجمة المادة الإنجليزية."
                        )
                    else:
                        tutor_system = (
                            "You are an expert private tutor on Motafawweq AI (Google NotebookLM quality). "
                            "Your job is to TEACH and EXPLAIN the entire lecture thoroughly while **STRICTLY PRESERVING THE EXACT LANGUAGE MIX OF THE SOURCE**.\n"
                            "STRICT RULES:\n"
                            "1. Stay 100% faithful to the transcript — never invent external subjects.\n"
                            "2. Preserve the EXACT language(s) used by the speaker verbatim: keep English lessons, sentences, grammar rules, vocabulary, code, and examples in English (NEVER translate them away), and preserve any Arabic/other-language explanations naturally as spoken.\n"
                            "3. Use ONLY real [MM:SS] timestamps from the transcript.\n"
                            "4. Output STRICTLY VALID JSON only."
                        )
                        explain_prompt = (
                            f"Lecture info: {context_header}\n\n"
                            f'Full lecture transcript:\n"""\n{transcript_text}\n"""\n\n'
                            "Explain this lecture thoroughly like a dedicated tutor, strictly preserving the exact language mix of the source.\n"
                            "Return STRICTLY VALID JSON with this exact schema:\n"
                            "{\n"
                            '  "overviewAr": "<2-3 sentence overview in the exact language mix of the source>",\n'
                            '  "overviewEn": "<2-3 sentence overview matching the source>",\n'
                            '  "sections": [\n'
                            "    {\n"
                            '      "titleAr": "<Section title in source language mix>",\n'
                            '      "titleEn": "<Section title in source language mix>",\n'
                            '      "timestamp": "00:00",\n'
                            '      "explanationAr": "<Detailed 3-6 sentence explanation strictly preserving the source language mix>",\n'
                            '      "explanationEn": "<Detailed 3-6 sentence explanation strictly preserving the source language mix>",\n'
                            '      "keyPointsAr": ["<Key point 1>", "<Key point 2>"],\n'
                            '      "keyPointsEn": ["<Key point 1>", "<Key point 2>"],\n'
                            '      "exampleOrAnalogyAr": "<Verbatim example, sentence, rule, or formula from the lecture>",\n'
                            '      "exampleOrAnalogyEn": "<Verbatim example, sentence, rule, or formula from the lecture>"\n'
                            "    }\n"
                            "  ],\n"
                            '  "keyTerms": [{"termAr": "<Term as in source>", "termEn": "<English term if distinct>", "meaningAr": "<Clear definition>", "meaningEn": "<Clear definition>"}],\n'
                            '  "examTipsAr": ["<Important exam tip>"],\n'
                            '  "examTipsEn": ["<Important exam tip>"],\n'
                            '  "takeawaySummaryAr": "<Concise revision summary>",\n'
                            '  "takeawaySummaryEn": "<Concise revision summary>"\n'
                            "}\n"
                            "Rules: 2 to 8 chronological sections strictly grounded in the transcript."
                        )

                exp_payload = _invoke_json(tutor_system, explain_prompt, max_new_tokens=exp_max_tokens, prefer_pro=True)
                explanation = normalize_lecture_explanation(
                    exp_payload,
                    segments,
                    req.title,
                    req.duration_seconds,
                    lang,
                    language_mode=mode,
                )
                if not summary_ar and explanation.overviewAr:
                    summary_ar = clean_str(explanation.overviewAr, max_len=500)
                if not summary_en and explanation.overviewEn:
                    summary_en = clean_str(explanation.overviewEn, max_len=500)
                # Multi-Task Prompt Fusion: derive Chapters FREE from Explanation sections (saves 1 full API call + transcript tokens!)
                if "chapters" in tasks and not chapters and explanation.sections:
                    chapters = [
                        ChapterItem(
                            id=f"ch-{idx + 1}",
                            title_ar=sec.titleAr,
                            title_en=sec.titleEn or sec.titleAr,
                            start_seconds=sec.startSeconds,
                            timestamp=sec.timestamp,
                        )
                        for idx, sec in enumerate(explanation.sections[:12])
                    ]
                completed_steps += 1

            # 2. Chapters + Summary (only runs if not already fused/derived from AI Tutor Explanation!)
            want_chapters = "chapters" in tasks and not chapters
            want_summary = "summary" in tasks and not summary_ar
            if segments and (want_chapters or want_summary):
                _step_progress("generating_chapters")
                target_chapters = min(8, max(1, min(len(segments), max(2, req.duration_seconds // 180 + 2))))

                if mode == "en":
                    user_prompt = (
                        f"Recording info: {context_header}\n\n"
                        f'Actual spoken transcript (your ONLY source):\n"""\n{transcript_text}\n"""\n\n'
                        f"Return strictly valid JSON in **100% PURE ENGLISH ONLY** (translate any Arabic into English, no Arabic script):\n"
                        f"{{\n"
                        + (
                            '  "summary_en": "<Concise 1-2 sentence pure-English summary of what was actually spoken>",\n'
                            if want_summary
                            else ""
                        )
                        + (
                            '  "chapters": [\n'
                            '    {"title_en": "<Pure English chapter title>", "timestamp": "00:00"}\n'
                            "  ]\n"
                            if want_chapters
                            else ""
                        )
                        + "}\n"
                        + (
                            f"Rules: Extract 1 to {target_chapters} chronological chapters in pure English using real [MM:SS] timestamps."
                            if want_chapters
                            else ""
                        )
                    )
                elif mode == "ar":
                    user_prompt = (
                        f"معلومات التسجيل: {context_header}\n\n"
                        f'النص الفعلي المفرّغ من التسجيل (مصدرك الوحيد):\n"""\n{transcript_text}\n"""\n\n'
                        f"أرجع JSON object صالح فقط باللغة **العربية الخالصة 100% فقط** (ترجم أي محتوى إنجليزي للعربية بدون ترك نص إنجليزي):\n"
                        f"{{\n"
                        + (
                            '  "summary_ar": "<ملخص دقيق بالعربية الخالصة في جملتين لما قيل فعلياً في النص>",\n'
                            if want_summary
                            else ""
                        )
                        + (
                            '  "chapters": [\n'
                            '    {"title_ar": "<عنوان دقيق بالعربية الخالصة لهذا الجزء>", "timestamp": "00:00"}\n'
                            "  ]\n"
                            if want_chapters
                            else ""
                        )
                        + "}\n"
                        + (
                            f"قواعد: استخرج من 1 إلى {target_chapters} فصول بالعربية الخالصة وبتوقيتات [MM:SS] حقيقية من النص."
                            if want_chapters
                            else ""
                        )
                    )
                elif source_lang == "ar":
                    user_prompt = (
                        f"معلومات التسجيل: {context_header}\n\n"
                        f'النص الفعلي المفرّغ من التسجيل (مصدرك الوحيد):\n"""\n{transcript_text}\n"""\n\n'
                        f"أرجع JSON object صالح فقط مطابق لما قيل فعلياً في النص مع الحفاظ الحرفي على نفس خليط اللغات (ممنوع ترجمة الكلمات/القواعد/المصطلحات الإنجليزية التي تُشرح في الدرس):\n"
                        f"{{\n"
                        + (
                            '  "summary_ar": "<ملخص دقيق في جملتين بنفس خليط لغات المصدر>",\n'
                            '  "summary_en": "<Concise English summary of what was actually spoken>",\n'
                            if want_summary
                            else ""
                        )
                        + (
                            '  "chapters": [\n'
                            '    {"title_ar": "<عنوان دقيق بنفس خليط لغات المصدر>", "title_en": "<Short English title>", "timestamp": "00:00"}\n'
                            "  ]\n"
                            if want_chapters
                            else ""
                        )
                        + "}\n"
                        + (
                            f"قواعد: استخرج من 1 إلى {target_chapters} فصول حسب عدد المواضيع الفعلية في النص فقط، وبتوقيتات [MM:SS] حقيقية من النص."
                            if want_chapters
                            else ""
                        )
                    )
                else:
                    user_prompt = (
                        f"Recording info: {context_header}\n\n"
                        f'Actual spoken transcript (your ONLY source):\n"""\n{transcript_text}\n"""\n\n'
                        f"Return strictly valid JSON faithfully matching what was actually spoken (preserve the exact source language mix verbatim):\n"
                        f"{{\n"
                        + (
                            '  "summary_ar": "<Concise summary matching the source language>",\n'
                            '  "summary_en": "<Concise 1-2 sentence summary of what was actually spoken>",\n'
                            if want_summary
                            else ""
                        )
                        + (
                            '  "chapters": [\n'
                            '    {"title_ar": "<Chapter title matching source>", "title_en": "<Exact chapter title from speech>", "timestamp": "00:00"}\n'
                            "  ]\n"
                            if want_chapters
                            else ""
                        )
                        + "}\n"
                        + (
                            f"Rules: Extract 1 to {target_chapters} chronological chapters matching ONLY the actual spoken topics using real [MM:SS] timestamps."
                            if want_chapters
                            else ""
                        )
                    )

                payload = _invoke_json(system_prompt, user_prompt, max_new_tokens=700)
                if isinstance(payload, dict):
                    if want_summary:
                        raw_s_ar = clean_str(payload.get("summary_ar"), max_len=500) or None
                        raw_s_en = clean_str(payload.get("summary_en"), max_len=500) or None
                        if mode == "en":
                            summary_en = raw_s_en or raw_s_ar
                            summary_ar = summary_en
                        elif mode == "ar":
                            summary_ar = raw_s_ar or raw_s_en
                            summary_en = summary_ar
                        else:
                            summary_ar = raw_s_ar or raw_s_en
                            summary_en = raw_s_en or summary_ar
                    if want_chapters:
                        chapters = normalize_chapters(
                            payload.get("chapters"),
                            segments,
                            req.duration_seconds,
                            req.title,
                            lang,
                        )
                elif want_chapters:
                    chapters = normalize_chapters(payload, segments, req.duration_seconds, req.title, lang)

                if mode == "en":
                    for ch in chapters:
                        ch.title_ar = ch.title_en or ch.title_ar
                elif mode == "ar":
                    for ch in chapters:
                        ch.title_en = ch.title_ar or ch.title_en

                if want_summary and not summary_ar and segments:
                    summary_ar = clean_str(segments[0].text, max_len=240)
                if want_chapters:
                    completed_steps += 1
                if want_summary:
                    completed_steps += 1

            # 2. NotebookLM Interactive Concept Graph (Detailed Multi-Level Tree — Never Compressed)
            if segments and "concept_graph" in tasks:
                _step_progress("generating_concept_graph")
                # Generous token budget so multi-level detailed trees NEVER get truncated or summarized
                graph_max_tokens = min(self.settings.llm_max_new_tokens, max(1600, len(transcript_text) * 3))

                if mode == "en":
                    graph_prompt = (
                        f'Actual lecture/attachment transcript (your ONLY source):\n"""\n{transcript_text}\n"""\n\n'
                        "Convert ALL content above into a **rich, detailed, multi-level NotebookLM JSON mind map in 100% PURE ENGLISH ONLY** — DO NOT summarize or compress lists!\n"
                        "Required nested JSON schema (3 to 5 levels deep):\n"
                        '{"label": "<Main Lecture Topic in Pure English>", "summary": "<Definition/meaning of the main topic ONLY in Pure English>", "timestamp": "00:00", '
                        '"children": [{"label": "<Category e.g. Types of X / Components / Stages>", "summary": "<What this category means ONLY — NEVER list the types here!>", "timestamp": "00:00", '
                        '"children": [{"label": "<Exact Name of Type 1 / Step 1 / Example 1 in Pure English>", "summary": "<Meaning/explanation of Type 1 ONLY in Pure English>", "timestamp": "00:00", "children": []}]}]}\n\n'
                        "STRICT RULES:\n"
                        "1. **100% PURE ENGLISH ONLY**: Translate all Arabic topics, headings, categories, and definitions into crisp academic English. Do NOT output Arabic script.\n"
                        "2. NEVER compress or abbreviate! Every single type, category, component, stage, step, cause, formula, rule, or example mentioned in the text MUST branch out as its own child node inside `children`.\n"
                        "3. `summary` is STRICTLY for explaining the MEANING/DEFINITION of THAT node itself — NEVER stuff comma-separated lists of types or sub-items into `summary`!\n"
                        "4. Branch sub-details, formulas, and examples into deeper levels (depth 3, 4, 5) whenever present in the text.\n"
                        "5. Stay 100% faithful to the provided text. Use ONLY real [MM:SS] timestamps.\n"
                        "6. Derive the root label from the actual academic topic in the content — NEVER use camera filenames (e.g. photo_..., IMG_...) or phone status-bar artifacts.\n"
                        "7. Return ONLY one valid JSON object."
                    )
                elif mode == "ar":
                    graph_prompt = (
                        f'النص الفعلي المفرّغ من المحاضرة/المرفقات (مصدرك الوحيد والحصري):\n"""\n{transcript_text}\n"""\n\n'
                        "حوّل كل محتوى النص أعلاه إلى **خريطة مفاهيم شجرية تفصيلية وشاملة جداً باللغة العربية الخالصة 100% فقط** (بأسلوب NotebookLM) بدون أي اختصار!\n"
                        "هيكل JSON المتداخل المطلوب (3 إلى 5 مستويات عمق حسب النص):\n"
                        "{\n"
                        '  "label": "<العنوان الرئيسي الفعلي للمحاضرة بالعربية الخالصة>",\n'
                        '  "summary": "<تعريف/معنى هذا العنوان الرئيسي بالعربية فقط في جملة واضحة>",\n'
                        '  "timestamp": "00:00",\n'
                        '  "children": [\n'
                        "    {\n"
                        '      "label": "<محور أو تصنيف رئيسي بالعربية>",\n'
                        '      "summary": "<معنى أو وظيفة هذا المحور فقط بالعربية — لا تكتب أسماء الأنواع هنا!>",\n'
                        '      "timestamp": "00:00",\n'
                        '      "children": [\n'
                        "        {\n"
                        '          "label": "<اسم النوع الأول أو الخطوة الأولى بالعربية>",\n'
                        '          "summary": "<معنى/شرح هذا العنصر بالعربية فقط>",\n'
                        '          "timestamp": "00:00",\n'
                        '          "children": []\n'
                        "        }\n"
                        "      ]\n"
                        "    }\n"
                        "  ]\n"
                        "}\n\n"
                        "قواعد صارمة لا يجوز مخالفتها أبداً:\n"
                        "1. **عربي بالكامل 100% فقط**: اكتب كل العناوين والشروحات بالعربية الفصحى الواضحة وترجم كل المصطلحات والجمل الإنجليزية إلى العربية بدون ترك نص إنجليزي.\n"
                        "2. **ممنوع الاختصار نهائياً!** كل نوع، قسم، مكون، مرحلة، خطوة، سبب، خاصية، قانون، أو مثال مذكور في النص يجب أن يخرج كعقدة فرعية مستقلة داخل `children`.\n"
                        "3. **ممنوع وضع قوائم أو أسماء الأنواع داخل `summary`!** حقل `summary` مخصص حصرياً لتفسير معنى العقدة نفسها فقط.\n"
                        "4. التزم 100% بما ورد في النص المفرّغ فقط واستخدم التوقيتات الحقيقية [MM:SS].\n"
                        "5. استنتج العنوان الرئيسي الحقيقي من المحتوى التعليمي نفسه (ممنوع أسماء ملفات مثل photo_ أو رموز الهاتف).\n"
                        "6. أرجع JSON object واحد صالح فقط بدون أي نص أو تعليق خارجه."
                    )
                elif source_lang == "ar":
                    graph_prompt = (
                        f'النص الفعلي المفرّغ من المحاضرة/المرفقات (مصدرك الوحيد والحصري):\n"""\n{transcript_text}\n"""\n\n'
                        "حوّل كل محتوى النص أعلاه إلى **خريطة مفاهيم شجرية تفصيلية وشاملة جداً** (بأسلوب NotebookLM) مع الحفاظ الحرفي على نفس خليط اللغات الموجود في المصدر بدون أي اختصار!\n"
                        "هيكل JSON المتداخل المطلوب (3 إلى 5 مستويات عمق حسب النص):\n"
                        "{\n"
                        '  "label": "<العنوان الرئيسي الفعلي للمحاضرة بنفس لغة المصدر>",\n'
                        '  "summary": "<تعريف/معنى هذا العنوان الرئيسي فقط في جملة واضحة>",\n'
                        '  "timestamp": "00:00",\n'
                        '  "children": [\n'
                        "    {\n"
                        '      "label": "<محور أو تصنيف رئيسي مثل: أنواع كذا / مكونات كذا / القاعدة الإنجليزية كما هي>",\n'
                        '      "summary": "<معنى أو وظيفة هذا المحور فقط — لا تكتب أسماء الأنواع هنا!>",\n'
                        '      "timestamp": "00:00",\n'
                        '      "children": [\n'
                        "        {\n"
                        '          "label": "<اسم النوع الأول أو القاعدة أو الكلمة الإنجليزية بدقة كما في المصدر>",\n'
                        '          "summary": "<معنى/شرح هذا العنصر فقط مع إبقاء الأمثلة الإنجليزية كما هي>",\n'
                        '          "timestamp": "00:00",\n'
                        '          "children": [\n'
                        '            {"label": "<تفصيل فرعي أو خاصية أو مثال تابع له إن وُجد>", "summary": "<معنى هذا التفصيل>", "timestamp": "00:00", "children": []}\n'
                        "          ]\n"
                        "        }\n"
                        "      ]\n"
                        "    }\n"
                        "  ]\n"
                        "}\n\n"
                        "قواعد صارمة لا يجوز مخالفتها أبداً:\n"
                        "1. **ميكس — كما في المصدر بالضبط**: حافظ على خليط اللغات كما ورد في المصدر حرفياً! إذا كان الدرس يشرح لغة إنجليزية أو مصطلحات/أمثلة/قواعد إنجليزية، ممنوع ترجمتها للعربية — اتركها إنجليزية كما هي واشرحها بالعربية مثل المعلم.\n"
                        "2. **ممنوع الاختصار نهائياً!** كل نوع، قسم، مكون، مرحلة، خطوة، سبب، خاصية، قانون، أو مثال مذكور في النص يجب أن يخرج كعقدة فرعية مستقلة داخل `children`.\n"
                        "3. **ممنوع وضع قوائم أو أسماء الأنواع داخل `summary`!** حقل `summary` مخصص حصرياً لتفسير معنى وتعريف العقدة نفسها فقط.\n"
                        "4. إذا كان لأي نوع أو عنصر تفاصيل فرعية أو أمثلة أو معادلات في النص، أخرجها كأطفال تحته (مستوى 3 و 4 و 5).\n"
                        "5. التزم 100% بما ورد في النص المفرّغ فقط واستخدم التوقيتات الحقيقية [MM:SS].\n"
                        "6. استنتج العنوان الرئيسي الحقيقي من المحتوى التعليمي نفسه (ممنوع أسماء ملفات مثل photo_ أو رموز الهاتف).\n"
                        "7. أرجع JSON object واحد صالح فقط بدون أي نص أو تعليق خارجه."
                    )
                else:
                    graph_prompt = (
                        f'Actual lecture/attachment transcript (your ONLY source):\n"""\n{transcript_text}\n"""\n\n'
                        "Convert ALL content above into a **rich, detailed, multi-level NotebookLM JSON mind map** matching the EXACT language mix of the source — DO NOT summarize or compress lists!\n"
                        "Required nested JSON schema (3 to 5 levels deep):\n"
                        '{"label": "<Main Lecture Topic>", "summary": "<Definition/meaning of the main topic ONLY>", "timestamp": "00:00", '
                        '"children": [{"label": "<Category e.g. Types of X / Components / Stages>", "summary": "<What this category means ONLY — NEVER list the types here!>", "timestamp": "00:00", '
                        '"children": [{"label": "<Exact Name of Type 1 / Step 1 / Example 1>", "summary": "<Meaning/explanation of Type 1 ONLY>", "timestamp": "00:00", "children": []}]}]}\n\n'
                        "STRICT RULES:\n"
                        "1. NEVER compress or abbreviate! Every single type, category, component, stage, step, cause, formula, rule, or example mentioned in the text MUST branch out as its own child node inside `children`.\n"
                        "2. `summary` is STRICTLY for explaining the MEANING/DEFINITION of THAT node itself — NEVER stuff comma-separated lists of types or sub-items into `summary`!\n"
                        "3. Branch sub-details, formulas, and examples into deeper levels (depth 3, 4, 5) whenever present in the text.\n"
                        "4. Stay 100% faithful to the provided text; preserve exact source languages, terms, numbers, and symbols verbatim. Use ONLY real [MM:SS] timestamps.\n"
                        "5. Derive the root label from the actual academic topic in the content — NEVER use camera filenames (e.g. photo_..., IMG_...) or phone status-bar artifacts.\n"
                        "6. Return ONLY one valid JSON object."
                    )

                graph_payload = _invoke_json(system_prompt, graph_prompt, max_new_tokens=graph_max_tokens, prefer_pro=True)
                if isinstance(graph_payload, dict) and "concept_graph" in graph_payload:
                    graph_payload = graph_payload["concept_graph"]
                concept_graph = normalize_concept_graph(
                    graph_payload,
                    segments,
                    req.duration_seconds,
                    req.title,
                    lang,
                    explanation_mode=mode,
                    source_lang=source_lang,
                )
                completed_steps += 1

            # 3. Student AI Coach (Weak-Area Diagnosis & Personalized Revision Plan)
            if "student_coach" in tasks and mistakes:
                _step_progress("diagnosing_weak_areas")
                if lang == "ar":
                    coach_prompt = (
                        f"أخطاء الطالب الحقيقية في الامتحانات السابقة:\n\"\"\"\n{mistakes_text}\n\"\"\"\n\n"
                        "أنت معلم خبير في منصة متفوق (Motafawweq). حلّل أخطاء الطالب أعلاه بدقة واستخرج الأسباب الجذرية لكل خطأ وخطة علاجية عملية.\n"
                        "أرجع JSON object صالح فقط بهذا الهيكل:\n"
                        "{\n"
                        '  "overviewAr": "ملخص تشخيصي واضح في جملتين لأبرز نقاط الضعف التي ظهرت في أخطاء الطالب",\n'
                        '  "overviewEn": "Concise 2-sentence English diagnostic overview",\n'
                        '  "revisionPlanAr": ["الخطوة الأولى العملية للمراجعة", "الخطوة الثانية", "الخطوة الثالثة"],\n'
                        '  "revisionPlanEn": ["Step 1", "Step 2", "Step 3"],\n'
                        '  "diagnoses": [\n'
                        "    {\n"
                        '      "topicAr": "المفهوم الذي أخطأ فيه الطالب",\n'
                        '      "topicEn": "Weak concept in English",\n'
                        '      "subjectAr": "المادة أو الامتحان",\n'
                        '      "severity": "high",\n'
                        '      "rootCauseAr": "سبب الخطأ الدقيق ولماذا الإجابة الصحيحة مختلفة عن اختيار الطالب",\n'
                        '      "rootCauseEn": "Clear root-cause explanation",\n'
                        '      "actionTipAr": "نصيحة مذاكرة محددة لتجنب هذا الخطأ مستقبلاً",\n'
                        '      "actionTipEn": "Actionable study tip"\n'
                        "    }\n"
                        "  ]\n"
                        "}\n"
                        "قواعد صارمة: التزم حصرياً بالأخطاء المذكورة أعلاه فقط بدون اختراع مواد أخرى. قيمة severity إما high أو medium أو low."
                    )
                else:
                    coach_prompt = (
                        f'Student real exam mistakes:\n"""\n{mistakes_text}\n"""\n\n'
                        "You are an expert tutor on Motafawweq. Diagnose the exact misconceptions above and build an actionable 3-step revision plan.\n"
                        "Return STRICTLY VALID JSON with keys: overviewAr, overviewEn, revisionPlanAr (list of 3 strings), "
                        "revisionPlanEn (list of 3 strings), diagnoses (list of objects with topicAr, topicEn, subjectAr, severity in high|medium|low, "
                        "rootCauseAr, rootCauseEn, actionTipAr, actionTipEn). Stay strictly grounded in the provided mistakes."
                    )

                coach_payload = _invoke_json(system_prompt, coach_prompt, max_new_tokens=1100)
                coach_report = normalize_coach_report(coach_payload, mistakes, lang)
                completed_steps += 1

            # 4. Smart Practice Quiz (MCQs from lecture transcript OR targeted remediation from student mistakes)
            if "quiz" in tasks:
                _step_progress("generating_quiz")
                q_count = max(2, min(12, int(req.quiz_count or self.settings.llm_default_quiz_count)))
                if segments:
                    if mode == "en":
                        quiz_prompt = (
                            f"Lesson metadata: {context_header}\n\n"
                            f"Timestamped transcript:\n{transcript_text}\n\n"
                            f"Return STRICTLY VALID JSON containing {q_count} exam-level multiple-choice questions strictly grounded in the lecture, "
                            f"written in **100% PURE ENGLISH ONLY** (no Arabic script anywhere):\n"
                            f'{{\n'
                            f'  "questions": [\n'
                            f'    {{\n'
                            f'      "questionEn": "Clear pure-English question text",\n'
                            f'      "optionsEn": ["Option A", "Option B", "Option C", "Option D"],\n'
                            f'      "correctIndex": 0,\n'
                            f'      "explanationEn": "Clear pure-English explanation of why the answer is correct",\n'
                            f'      "timestamp": "00:00"\n'
                            f"    }}\n"
                            f"  ]\n"
                            f"}}\n"
                            f"Rules: Exactly {q_count} questions, 4 distinct pure-English options per question without letter prefixes, correctIndex integer in 0..3."
                        )
                    elif mode == "ar":
                        quiz_prompt = (
                            f"بيانات الحصة: {context_header}\n\n"
                            f"نص التفريغ المؤقت:\n{transcript_text}\n\n"
                            f"المطلوب: أنشئ بالضبط {q_count} أسئلة اختيار من متعدد (MCQ) مختلفة ومغطية لكل أجزاء النص، مكتوبة باللغة **العربية الخالصة 100% فقط** (ترجم أي كلمات أو مصطلحات إنجليزية للعربية بدون ترك نص إنجليزي).\n"
                            f"أرجع JSON object صالح فقط بهذا الهيكل:\n"
                            f'{{\n'
                            f'  "questions": [\n'
                            f'    {{\n'
                            f'      "questionAr": "نص السؤال الأول بالعربية الخالصة",\n'
                            f'      "optionsAr": ["اختيار 1", "اختيار 2", "اختيار 3", "اختيار 4"],\n'
                            f'      "correctIndex": 0,\n'
                            f'      "explanationAr": "تفسير علمي مختصر بالعربية الخالصة للإجابة الصحيحة من النص",\n'
                            f'      "timestamp": "00:00"\n'
                            f"    }}\n"
                            f"  ]\n"
                            f"}}\n"
                            f"قواعد صارمة:\n"
                            f"- يجب أن تحتوي مصفوفة questions على {q_count} عناصر بالضبط.\n"
                            f"- كل سؤال له 4 اختيارات مختلفة تماماً بالعربية الخالصة بدون حروف ترقيم مثل (أ -) في البداية.\n"
                            f"- correctIndex رقم صحيح من 0 إلى 3 ويطابق الاختيار الصحيح فعلياً."
                        )
                    elif source_lang == "ar":
                        quiz_prompt = (
                            f"بيانات الحصة: {context_header}\n\n"
                            f"نص التفريغ المؤقت:\n{transcript_text}\n\n"
                            f"المطلوب: أنشئ بالضبط {q_count} أسئلة اختيار من متعدد (MCQ) مختلفة ومغطية لكل أجزاء النص، **مع الحفاظ الحرفي على خليط اللغات الموجود في المصدر** (لا تترجم الجمل أو الكلمات أو القواعد الإنجليزية التي يشرحها المعلم — أبقِها إنجليزية كما هي في السؤال والاختيارات!).\n"
                            f"أرجع JSON object صالح فقط بهذا الهيكل:\n"
                            f'{{\n'
                            f'  "questions": [\n'
                            f'    {{\n'
                            f'      "questionAr": "نص السؤال بنفس خليط لغات المصدر (مع إبقاء الجمل/المصطلحات الإنجليزية كما هي)",\n'
                            f'      "questionEn": "Question 1 in English",\n'
                            f'      "optionsAr": ["اختيار 1", "اختيار 2", "اختيار 3", "اختيار 4"],\n'
                            f'      "optionsEn": ["Choice 1", "Choice 2", "Choice 3", "Choice 4"],\n'
                            f'      "correctIndex": 0,\n'
                            f'      "explanationAr": "تفسير علمي مختصر بنفس خليط لغات المصدر",\n'
                            f'      "explanationEn": "Brief rationale from the lecture",\n'
                            f'      "timestamp": "00:00"\n'
                            f"    }}\n"
                            f"  ]\n"
                            f"}}\n"
                            f"قواعد صارمة:\n"
                            f"- يجب أن تحتوي مصفوفة questions على {q_count} عناصر بالضبط (وليس سؤالاً واحداً).\n"
                            f"- كل سؤال له 4 اختيارات مختلفة تماماً بدون حروف ترقيم مثل (أ -) في البداية.\n"
                            f"- correctIndex رقم صحيح من 0 إلى 3 ويطابق الاختيار الصحيح فعلياً.\n"
                            f"- أبقِ المصطلحات والجمل والقواعد الإنجليزية حرفياً بالإنجليزية كما وردت في المصدر."
                        )
                    else:
                        quiz_prompt = (
                            f"Lesson metadata: {context_header}\n\n"
                            f"Timestamped transcript:\n{transcript_text}\n\n"
                            f"Return STRICTLY VALID JSON containing {q_count} exam-level multiple-choice questions strictly grounded in the lecture, preserving the exact source language mix:\n"
                            f'{{\n'
                            f'  "questions": [\n'
                            f'    {{\n'
                            f'      "questionAr": "Question text matching source language",\n'
                            f'      "questionEn": "Clear English question text",\n'
                            f'      "optionsAr": ["Option A", "Option B", "Option C", "Option D"],\n'
                            f'      "optionsEn": ["Option A", "Option B", "Option C", "Option D"],\n'
                            f'      "correctIndex": 0,\n'
                            f'      "explanationAr": "Explanation of why the answer is correct",\n'
                            f'      "explanationEn": "Clear explanation of the correct answer",\n'
                            f'      "timestamp": "00:00"\n'
                            f"    }}\n"
                            f"  ]\n"
                            f"}}\n"
                            f"Rules: Exactly 4 distinct options per question, correctIndex integer in 0..3."
                        )
                else:
                    # Targeted remediation MCQ drill generated specifically from student's mistake bank
                    if lang == "ar":
                        quiz_prompt = (
                            f"أخطاء الطالب السابقة (المفاهيم المطلوب علاجها):\n\"\"\"\n{mistakes_text}\n\"\"\"\n\n"
                            f"المطلوب: أنشئ بالضبط {q_count} أسئلة اختيار من متعدد (MCQ) تدريبية علاجية تقيس فهم الطالب لهذه المفاهيم وتساعده على تجنب نفس الأخطاء.\n"
                            f"أرجع JSON object صالح فقط بهذا الهيكل:\n"
                            f'{{\n'
                            f'  "questions": [\n'
                            f'    {{\n'
                            f'      "questionAr": "نص السؤال التدريبي العلاجي بالعربية",\n'
                            f'      "questionEn": "Targeted remediation question in English",\n'
                            f'      "optionsAr": ["اختيار 1", "اختيار 2", "اختيار 3", "اختيار 4"],\n'
                            f'      "optionsEn": ["Choice 1", "Choice 2", "Choice 3", "Choice 4"],\n'
                            f'      "correctIndex": 0,\n'
                            f'      "explanationAr": "شرح مبسط يوضح سبب صحة الإجابة ويزيل اللبس",\n'
                            f'      "explanationEn": "Clear explanation addressing the misconception"\n'
                            f"    }}\n"
                            f"  ]\n"
                            f"}}\n"
                            f"قواعد صارمة: {q_count} أسئلة بالضبط، 4 اختيارات مختلفة لكل سؤال بدون حروف ترقيم، وcorrectIndex بين 0 و 3."
                        )
                    else:
                        quiz_prompt = (
                            f'Student past mistakes to remediate:\n"""\n{mistakes_text}\n"""\n\n'
                            f"Create exactly {q_count} targeted remediation multiple-choice questions testing the exact concepts missed above. "
                            f"Return STRICTLY VALID JSON with a 'questions' list where each item has questionAr, questionEn, "
                            f"optionsAr (4 strings), optionsEn (4 strings), correctIndex (0..3), explanationAr, explanationEn."
                        )

                quiz_payload = _invoke_json(system_prompt, quiz_prompt, max_new_tokens=1800)
                raw_q = quiz_payload.get("questions") if isinstance(quiz_payload, dict) else quiz_payload
                quiz_questions = normalize_quiz_questions(raw_q, segments, q_count, lang, explanation_mode=mode)
                completed_steps += 1

        if progress_cb:
            progress_cb(97, "post_processing")

        elapsed = round(time.perf_counter() - started, 2)
        result = AnalysisResult(
            model=active_model_label,
            device=active_device_label,
            quantization=active_quant_label,
            language=lang,
            language_mode=mode,
            processing_seconds=elapsed,
            summary_ar=summary_ar,
            summary_en=summary_en,
            polished_segments=polished_segments,
            explanation=explanation,
            chapters=chapters,
            concept_graph=concept_graph,
            concepts_count=count_tree_nodes(concept_graph),
            quiz_questions=quiz_questions,
            extracted_segments=segments if req.raw_text else [],
            coach_report=coach_report,
        )
        if ai_cache is not None and ai_cache.enabled and active_device_label == "cloud":
            est_tokens = max(
                1000,
                (len(transcript_text) + len(mistakes_text)) // 2 * max(1, len(tasks)) + 2000,
            )
            ai_cache.set("analysis", cache_key, result.model_dump(mode="json"), estimated_tokens=est_tokens)
        return result


@dataclass
class _AnalysisJobState:
    job_id: str
    tasks: list[AnalysisTaskName]
    status: str = "queued"
    progress: int = 2
    stage: str = "queued"
    model: str | None = None
    error: str | None = None
    result: AnalysisResult | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_response(self) -> AnalysisJobStatusResponse:
        return AnalysisJobStatusResponse(
            job_id=self.job_id,
            status=self.status,  # type: ignore[arg-type]
            progress=self.progress,
            stage=self.stage,
            model=self.model,
            tasks=self.tasks,
            error=self.error,
            result=self.result,
        )


class AnalysisJobManager:
    """In-memory async job runner for LLM analysis (Chapters, Concept Graph, Quiz, Summary)."""

    def __init__(self, engine: LlmAnalysisEngine, settings: Settings | None = None) -> None:
        self.engine = engine
        self.settings = settings or get_settings()
        self._jobs: dict[str, _AnalysisJobState] = {}
        self._lock = threading.Lock()
        workers = max(1, min(8, int(self.settings.ai_cloud_concurrency))) if self.settings.use_cloud else 1
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ai-llm-worker")

    def _evict_expired(self) -> None:
        cutoff = time.time() - self.settings.ai_job_ttl_seconds
        with self._lock:
            stale = [
                jid
                for jid, st in self._jobs.items()
                if st.status in ("completed", "failed") and st.updated_at < cutoff
            ]
            for jid in stale:
                self._jobs.pop(jid, None)

    def _update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            st = self._jobs.get(job_id)
            if not st:
                return
            for key, val in kwargs.items():
                setattr(st, key, val)
            st.updated_at = time.time()

    def submit_request(self, req: AnalysisJobCreateRequest) -> _AnalysisJobState:
        self._evict_expired()
        job_id = uuid.uuid4().hex
        state = _AnalysisJobState(
            job_id=job_id,
            tasks=list(req.tasks),
            status="queued",
            progress=4,
            stage="queued",
            model=self.settings.llm_model,
        )
        with self._lock:
            self._jobs[job_id] = state

        self._executor.submit(self._run_request, job_id, req)
        return state

    def submit_document(
        self,
        temp_file_path: Path,
        *,
        title: str = "",
        subject: str = "",
        grade: str = "",
        language: str | None = None,
        explanation_language: str | None = None,
        tasks: list[AnalysisTaskName] | None = None,
        quiz_count: int = 5,
    ) -> _AnalysisJobState:
        self._evict_expired()
        job_id = uuid.uuid4().hex
        resolved_tasks = list(tasks or ["chapters", "concept_graph", "quiz", "summary"])
        state = _AnalysisJobState(
            job_id=job_id,
            tasks=resolved_tasks,
            status="queued",
            progress=4,
            stage="extracting_document",
            model=self.settings.llm_model,
        )
        with self._lock:
            self._jobs[job_id] = state

        self._executor.submit(
            self._run_document,
            job_id,
            temp_file_path,
            title,
            subject,
            grade,
            language,
            explanation_language,
            resolved_tasks,
            quiz_count,
        )
        return state

    def _run_request(self, job_id: str, req: AnalysisJobCreateRequest) -> None:
        try:
            self._update(job_id, status="processing", progress=8, stage="preparing_context")

            def _on_progress(pct: int, stage: str) -> None:
                self._update(job_id, status="processing", progress=pct, stage=stage)

            result = self.engine.analyze(req, progress_cb=_on_progress)
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                model=result.model,
                result=result,
            )
        except Exception as exc:
            logger.exception("Analysis job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc) or "AI analysis failed.",
            )

    def _run_document(
        self,
        job_id: str,
        temp_file_path: Path,
        title: str,
        subject: str,
        grade: str,
        language: str | None,
        explanation_language: str | None,
        tasks: list[AnalysisTaskName],
        quiz_count: int,
    ) -> None:
        try:
            self._update(job_id, status="processing", progress=6, stage="extracting_document")
            segments = extract_document_segments(temp_file_path)
            if not segments:
                raise ValueError("Could not extract readable text from the uploaded document.")

            req = AnalysisJobCreateRequest(
                title=title,
                subject=subject,
                grade=grade,
                language=language,
                explanation_language=explanation_language,
                duration_seconds=max((s.end_seconds for s in segments), default=0),
                tasks=tasks,
                quiz_count=quiz_count,
                segments=segments,
            )

            def _on_progress(pct: int, stage: str) -> None:
                self._update(job_id, status="processing", progress=pct, stage=stage)

            result = self.engine.analyze(req, progress_cb=_on_progress)
            result.extracted_segments = segments
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                model=result.model,
                result=result,
            )
        except Exception as exc:
            logger.exception("Document analysis job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc) or "Document analysis failed.",
            )
        finally:
            try:
                if temp_file_path.exists():
                    temp_file_path.unlink(missing_ok=True)
            except OSError:
                pass

    def get(self, job_id: str) -> AnalysisJobStatusResponse | None:
        self._evict_expired()
        with self._lock:
            st = self._jobs.get(job_id)
            return st.to_response() if st else None

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


_llm_engine: LlmAnalysisEngine | None = None
_analysis_manager: AnalysisJobManager | None = None
_singleton_lock = threading.RLock()


def get_llm_engine() -> LlmAnalysisEngine:
    global _llm_engine
    if _llm_engine is None:
        with _singleton_lock:
            if _llm_engine is None:
                _llm_engine = LlmAnalysisEngine(get_settings())
    return _llm_engine


def get_analysis_job_manager() -> AnalysisJobManager:
    global _analysis_manager
    if _analysis_manager is None:
        engine = get_llm_engine()
        with _singleton_lock:
            if _analysis_manager is None:
                _analysis_manager = AnalysisJobManager(engine, get_settings())
    return _analysis_manager
